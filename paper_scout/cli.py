from __future__ import annotations

import argparse
import shutil
from dataclasses import replace
from datetime import date
from pathlib import Path

from .config import load_config, load_profile
from .feedback import add_feedback, load_feedback
from .llm import semantic_select_papers, summarize_papers
from .profile_builder import generate_research_profile, write_generated_profile
from .ranker import rank_papers
from .report import write_report
from .sources import fetch_all
from .store import filter_seen, remember_candidates

MODEL_CHOICES = ["flash", "pro", "v4-flash", "v4-pro", "deepseek-v4-flash", "deepseek-v4-pro"]


def log(message: str) -> None:
    print(f"[paper-scout] {message}", flush=True)


def normalize_model(model: str | None) -> str | None:
    if not model:
        return None
    aliases = {
        "flash": "deepseek-v4-flash",
        "v4-flash": "deepseek-v4-flash",
        "deepseek-v4-flash": "deepseek-v4-flash",
        "pro": "deepseek-v4-pro",
        "v4-pro": "deepseek-v4-pro",
        "deepseek-v4-pro": "deepseek-v4-pro",
    }
    return aliases.get(model)


def main() -> None:
    parser = argparse.ArgumentParser(description="Daily arXiv/CCF-A paper scout.")
    subparsers = parser.add_subparsers(dest="command")

    feedback_parser = subparsers.add_parser("feedback", help="Record like/dislike feedback.")
    feedback_parser.add_argument("sentiment", choices=["liked", "disliked"])
    feedback_parser.add_argument("--title", required=True)
    feedback_parser.add_argument("--url", default="")
    feedback_parser.add_argument("--reason", default="")
    feedback_parser.add_argument("--keywords", default="", help="Comma-separated keywords.")
    feedback_parser.add_argument("--feedback", default="config/feedback.json")

    profile_parser = subparsers.add_parser("generate-profile", help="Generate a new research profile JSON.")
    profile_parser.add_argument("--advisor-url", required=True)
    profile_parser.add_argument("--paper", action="append", default=[], help="Reference paper PDF/TXT path or URL.")
    profile_parser.add_argument("--interest", default="", help="Extra free-form interest description.")
    profile_parser.add_argument("--output", default="config/profiles/generated_research_profile.json")
    profile_parser.add_argument("--overwrite", action="store_true")
    profile_parser.add_argument("--model", choices=MODEL_CHOICES)

    parser.add_argument("--config", default="config/settings.json")
    parser.add_argument("--profile", default="config/research_profile.json")
    parser.add_argument("--feedback", default="config/feedback.json")
    parser.add_argument("--model", choices=MODEL_CHOICES, help="Override both selection and summary models.")
    parser.add_argument("--select-model", choices=MODEL_CHOICES, help="Override only the paper selection model.")
    parser.add_argument("--summary-model", choices=MODEL_CHOICES, help="Override only the summary model.")
    parser.add_argument("--num-papers", type=int, help="Override how many papers to recommend.")
    parser.add_argument("--no-llm", action="store_true", help="Fetch and rank without DeepSeek.")
    parser.add_argument("--init", action="store_true", help="Create editable config files from examples.")
    args = parser.parse_args()

    if args.command == "feedback":
        add_feedback(
            args.feedback,
            args.sentiment,
            title=args.title,
            url=args.url,
            reason=args.reason,
            keywords=[kw.strip() for kw in args.keywords.split(",") if kw.strip()],
        )
        print(f"Recorded {args.sentiment} feedback: {args.title}")
        return

    if args.command == "generate-profile":
        config = load_config(args.config)
        model = normalize_model(args.model)
        if model:
            config.llm.model = model
        log(f"Generating new profile with {config.llm.model}...")
        profile = generate_research_profile(
            config.llm,
            advisor_url=args.advisor_url,
            papers=args.paper,
            extra_interests=args.interest,
        )
        path = write_generated_profile(profile, args.output, overwrite=args.overwrite)
        log(f"Wrote generated profile to {path}. Current config/research_profile.json was not modified.")
        return

    if args.init:
        log("Initializing editable config files...")
        _init_files()
        return

    log("Loading config/profile/feedback...")
    config = load_config(args.config)
    model = normalize_model(args.model)
    if model:
        config.llm.model = model
        config.llm.selection_model = model
        config.llm.summary_model = model
        log(f"Using model override for selection and summary: {config.llm.model}")
    select_model = normalize_model(args.select_model)
    if select_model:
        config.llm.selection_model = select_model
        log(f"Using selection model override: {config.llm.selection_model}")
    summary_model = normalize_model(args.summary_model)
    if summary_model:
        config.llm.summary_model = summary_model
        log(f"Using summary model override: {config.llm.summary_model}")
    if args.num_papers is not None:
        if args.num_papers < 0:
            raise ValueError("--num-papers must be >= 0")
        config.daily_recommendations = args.num_papers
        log(f"Using recommendation count override: {config.daily_recommendations}")
    profile = load_profile(args.profile)
    feedback = load_feedback(args.feedback)
    config.source.force_arxiv_refresh = _refresh_arxiv_cache_if_today_report_missing(
        config.output_dir,
        config.source.arxiv_cache_path,
    )
    log(f"Fetching candidates from the last {config.source.days_back} days...")
    candidates = fetch_all(config.source, profile)
    log(f"Fetched {len(candidates)} candidates.")
    log("Filtering already recommended papers...")
    fresh = filter_seen(config.database_path, candidates)
    log(f"{len(fresh)} fresh candidates remain.")
    selection_pool = fresh
    if len(selection_pool) < config.daily_recommendations and candidates:
        log(
            f"Only {len(selection_pool)} fresh candidates for {config.daily_recommendations} slots; "
            "allowing previously recommended candidates to fill the quota."
        )
        selection_pool = _fresh_then_seen(fresh, candidates)
    if args.no_llm:
        log("Running local rough ranking for test mode only...")
        ranked = rank_papers(selection_pool, profile, feedback)
        log("Skipping DeepSeek rerank and summary because --no-llm is set.")
        selected = ranked[: config.daily_recommendations]
        llm_summary = "DeepSeek call skipped because --no-llm was set."
    else:
        selection_llm = replace(config.llm, model=config.llm.selection_model)
        summary_llm = replace(config.llm, model=config.llm.summary_model)
        log(f"Scoring abstracts with DeepSeek ({selection_llm.model}); selecting top scored papers.")
        selected = semantic_select_papers(selection_llm, profile, feedback, selection_pool, config.daily_recommendations)
        log(f"DeepSeek selected {len(selected)} papers.")
        log(f"Calling DeepSeek summary ({summary_llm.model}) for {len(selected)} selected papers...")
        llm_summary = summarize_papers(summary_llm, profile, selected)
    log("Writing report and updating recommendation history...")
    report_path = write_report(config.output_dir, selected, llm_summary)
    if args.no_llm:
        log("Test run: not updating recommendation history.")
    else:
        remember_candidates(config.database_path, selection_pool, {paper.paper_id for paper in selected})
    log(f"Wrote {report_path}")


def _init_files() -> None:
    pairs = [
        (Path("config/settings.example.json"), Path("config/settings.json")),
        (Path("config/research_profile.example.json"), Path("config/research_profile.json")),
        (Path("config/feedback.example.json"), Path("config/feedback.json")),
    ]
    for src, dst in pairs:
        if dst.exists():
            print(f"exists: {dst}")
            continue
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, dst)
        print(f"created: {dst}")


def _fresh_then_seen(fresh: list, candidates: list) -> list:
    merged = []
    seen = set()
    for paper in fresh + candidates:
        if paper.paper_id in seen:
            continue
        merged.append(paper)
        seen.add(paper.paper_id)
    return merged


def _refresh_arxiv_cache_if_today_report_missing(output_dir: Path, arxiv_cache_path: Path) -> bool:
    today_report = output_dir / f"{date.today().isoformat()}-paper-scout.md"
    if today_report.exists():
        log(f"Today report already exists: {today_report}. Keeping arXiv cache.")
        return False
    if not arxiv_cache_path.exists():
        log(f"Today report does not exist: {today_report}. arXiv cache is already absent.")
        return True
    try:
        arxiv_cache_path.unlink()
    except OSError as exc:
        log(f"Could not delete arXiv cache {arxiv_cache_path}: {exc}. Will ignore it for this run.")
        return True
    log(f"Today report does not exist: {today_report}. Deleted arXiv cache: {arxiv_cache_path}")
    return True


if __name__ == "__main__":
    main()

# Daily Paper Scout

每天从 arXiv 和低频 OpenAlex/CCF-A 补充源里抓候选论文，再让 DeepSeek 按你的研究画像做语义筛选，输出约定数量的推荐论文、核心创新总结和后续研究思路。

正式运行不靠本地排序决定最终结果；本地排序只在 `--no-llm` 测试模式使用。

## 安装

```powershell
pip install -r requirements.txt
```

## DeepSeek 接入

推荐用环境变量：

```powershell
$env:DEEPSEEK_API_KEY = "sk-你的key"
```

永久写入用户环境变量：

```powershell
[Environment]::SetEnvironmentVariable("DEEPSEEK_API_KEY", "sk-你的key", "User")
```

## 模型分工

默认配置现在是：

- `selection_model`: `deepseek-v4-flash`，负责按摘要给候选论文逐篇语义打分
- `summary_model`: `deepseek-v4-pro`，负责最后中文总结和研究思路

临时覆盖：

```powershell
python run.py --select-model flash --summary-model pro
python run.py --select-model pro --summary-model pro
```

老参数 `--model` 还保留，表示把筛选和总结都改成同一个模型：

```powershell
python run.py --model flash
python run.py --model pro
```

## 运行

只测试抓取，不调用 DeepSeek，也不更新已推荐历史：

```powershell
python run.py --no-llm
```

正式运行：

```powershell
python run.py
```

指定最后推荐数量：

```powershell
python run.py --num-papers 5
python run.py --num-papers 8 --select-model flash --summary-model pro
```

运行时会显示进度，例如 arXiv 查询进度、DeepSeek 摘要打分进度和 pro 总结进度。

## 筛选逻辑

当前正式流程是：

1. arXiv/OpenAlex 先抓最近 `days_back` 天候选，默认最近 30 天。
2. DeepSeek flash 一次性读取候选论文标题和摘要，给每篇论文打 `0-100` 的语义相关分。
3. 程序按 DeepSeek 分数排序，取前 `--num-papers` 篇。
4. 最后用 DeepSeek pro 写中文总结。

DeepSeek 打过的摘要分会缓存到 `data/deepseek_score_cache.json`。缓存 key 会包含筛选模型、研究画像、反馈、论文 ID、题目和摘要，所以换方向、改反馈或摘要变化后会自动重新打分。

如果当天新候选已经都被推荐过，程序会允许复用最近缓存里的旧候选来补足数量。这样重复调参时不会因为 `fresh candidates = 0` 直接生成空报告。

DeepSeek API 本身不能直接联网搜索 arXiv；它只能判断我们提供给它的候选论文。因此系统仍然需要 arXiv API 或缓存来拿候选。为了避免 429 和变慢，程序会把 arXiv 结果缓存到 `data/arxiv_cache.json`。

启动时会自动检查今天的报告：

- 如果 `reports/YYYY-MM-DD-paper-scout.md` 已经存在，就继续使用 arXiv 缓存。
- 如果今天的报告不存在，就删除 `data/arxiv_cache.json`，强制重新从 arXiv 抓候选。
- 如果 Windows 拒绝删除缓存，本次运行也会直接忽略旧缓存并重新抓 arXiv。

## 研究画像

你的方向写在：

```text
config/research_profile.json
```

这里放导师主页、兴趣方向、选择策略、正负关键词和 seed papers。正式筛选时 DeepSeek 会读取这个画像和你的反馈。

## 反馈

不喜欢某篇，以后少推类似方向：

```powershell
python run.py feedback disliked --title "Paper title" --reason "too text-only" --keywords "text-only,survey"
```

喜欢某篇，以后多推类似方向：

```powershell
python run.py feedback liked --title "Paper title" --reason "query-guided VLM visual reasoning" --keywords "visual reasoning,concept activation"
```

反馈会写入：

```text
config/feedback.json
```

## 生成新方向画像

这个命令会生成新的研究画像 JSON，不会修改当前 `config/research_profile.json`：

```powershell
python run.py generate-profile `
  --advisor-url "https://example.edu/professor" `
  --paper "D:\path\to\reference1.pdf" `
  --paper "D:\path\to\reference2.pdf" `
  --interest "VLM visual reasoning and medical multimodal foundation models" `
  --output "config/profiles/new_direction.json" `
  --model pro
```

切换到新画像：

```powershell
python run.py --profile "config/profiles/new_direction.json"
```

## 常用配置

`config/settings.json`：

```json
{
  "daily_recommendations": 5,
  "source": {
    "days_back": 30,
    "max_candidates": 50,
    "arxiv_min_interval_hours": 6,
    "arxiv_query_delay_seconds": 4.0,
    "openalex_min_interval_hours": 168
  },
  "llm": {
    "model": "deepseek-v4-flash",
    "selection_model": "deepseek-v4-flash",
    "summary_model": "deepseek-v4-pro",
    "rerank_pool_size": 30,
    "score_cache_path": "data/deepseek_score_cache.json"
  }
}
```

`max_candidates` 是总候选上限，不是每个 arXiv 子查询的上限。默认 50，通常够 DeepSeek 从里面选 5 篇。

如果觉得 arXiv 太慢，可以增大 `arxiv_min_interval_hours`，更多使用缓存；如果候选太多导致 DeepSeek 慢，可以继续降低 `max_candidates` 或 `rerank_pool_size`。

## arXiv 429

默认策略：

- arXiv 子查询之间等待 `4` 秒。
- 遇到 429 后等待 `30` 秒并重试一次。
- 6 小时内重复运行会直接使用 `data/arxiv_cache.json`。

强制刷新 arXiv 缓存：

```powershell
Remove-Item data\arxiv_cache.json
```

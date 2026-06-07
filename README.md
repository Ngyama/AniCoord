# AniCoord

把 Bangumi.tv 动画的中文短评，自动标注到一个二维坐标系上，再按作品聚合、可视化。标注既可以调用云端 LLM ，也可以用从这些标注蒸馏出的、可本地运行的小模型。

两个维度：

- **x 轴：情绪性 ←→ 分析性** —— 评论是在抒发情绪还是在分析论证。
- **y 轴：文本外依据 ←→ 文本内依据** —— 评价依据来自作品内部还是作品外部。

附加指标：`specificity`（具体度）、`reasoning`（论证强度）、`emotional_intensity`（情绪强度）、`identity_score`（粉丝/控评倾向）、`confidence`（置信度）。



## 模型权重（LoRA 适配器）

> 适配器下载地址：**https://huggingface.co/PhalSyta/AniCoord-Qwen3-8B-QLoRA-v1**

仓库只含 LoRA 适配器（约 87 MB），底座 `Qwen/Qwen3-8B` 由 `transformers` 在运行时自动从 Hugging Face 下载。

```bash
hf download PhalSyta/AniCoord-Qwen3-8B-QLoRA-v1 --local-dir data/models/anicoord-adapter
```


## 环境准备

```bash
# 基础依赖（爬虫 / LLM 标注 / 可视化）
pip install -r requirements.txt

# 本地模型推理 / 训练依赖（需 NVIDIA GPU）
pip install -r requirements-train.txt
# 按你的 CUDA 版本安装 PyTorch，例如：
# pip install torch --index-url https://download.pytorch.org/whl/cu124
```

用云端 LLM 标注时，复制 `.env.example` 为 `.env` 并填入配置：

| 变量 | 说明 |
|---|---|
| `LLM_PROVIDER` | `google` 或 `openai_compatible` |
| `LLM_API_KEY` | 你的 API Key |
| `LLM_MODEL` | 标注用模型，如 `gemini-3.1-flash-lite` |
| `LLM_FALLBACK_MODELS` | 备用模型 |


## 推理

### 方式 A — 本地蒸馏模型

加载 LoRA 适配器对单条评论推理。完整的加载与推理示例（含 4-bit 量化、prompt 模板、关闭思考链等）见 Hugging Face 模型页：

**https://huggingface.co/PhalSyta/AniCoord-Qwen3-8B-QLoRA-v1**

### 方式 B — 云端 LLM（Gemini）

填好 `.env` 后，单条评论标注可直接调用客户端（下面的评论文本仅为演示，实际批量标注的评论来自数据库 `comments` 表）：

```python
from src.annotation.llm_client import LLMClient
from src.annotation.prompt import build_prompt

client = LLMClient()
print(client.annotate(build_prompt("伟大，无需多言")))  # 示例评论
```




## 完整流水线（从零复现）

### 1. 采集

```bash
python -m src.scripts.init_db                                  # 初始化数据库
python -m src.scripts.crawl_bangumi_rank --limit 24           # 排行榜 -> 作品列表
python -m src.scripts.crawl_bangumi_api --limit 24            # 作品元数据
python -m src.scripts.crawl_bangumi_comments --limit-works 24 --max-pages 9999 \
    --sleep-min 2 --sleep-max 4 --resume --fill-gaps          # 短评（断点续抓、补缺页）
```

### 2. LLM 标注

```bash
# 每部作品分层抽样 500 条，关闭思考链以省钱提速
python -m src.scripts.run_annotation --per-subject 500 --concurrency 30 --thinking-budget 0
python -m src.scripts.sample_check --n 30                     # 抽样检查标注质量
```

### 3. 聚合与导出

```bash
python -m src.scripts.run_analysis        # 聚合四象限比例 + 评分可靠度指数(SRI)
python -m src.scripts.export_results      # 导出 CSV
```

### 4. 可视化

```bash
python -m src.visualization.plot_scatter --subject-id 324   # 单作品散点
python -m src.visualization.plot_work_map                   # 24 部作品二维地图
python -m src.visualization.plot_stacked_bar                # 四象限比例堆叠柱
python -m src.visualization.plot_comment_length             # 平均字数柱状图
```

## 说明

- 采集时已设置访问间隔，请遵守 Bangumi 使用条款，勿高频请求。
- 评分维度具有较强主观性，所有标注与模型输出均为相对参考，不代表对作品质量的判断。

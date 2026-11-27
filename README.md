# comfyui_zngb_dotstts

dots.tts 时间轴对齐语音编辑与 Qwen3-ASR 转写节点包。

## 节点一览

分类：`ZNGBNodes/Audio/dots.tts`

| 节点 | 功能 |
|---|---|
| **dots.tts Edit Model Load** | 发现并校验 dots.tts.edit 模型，输出模型句柄；权重首次编辑时惰性加载 |
| **dots.tts Sampling Settings** | 采样参数配置（ODE 方法 / 步数 / CFG / 音色强度），连接后覆盖编辑节点同名参数 |
| **dots.tts Transcript-Grounded Speech Editing** | 时间轴对齐语音编辑：只重生成被修改的字幕段并塞回原时间槽，输出与源音频等长，可直接对齐视频 |
| **dots.tts ASR Transcription & Speaker Diarization** | Qwen3-ASR-1.7B + ForcedAligner 生成词级时间戳字幕；可选 CAM++ 说话人分离 |

## 典型工作流

```
LoadVideo → 提取音频 ──┬──→ ASR 转写 ──→ timeline_json ──┐
                       │                                ├──→ 时间轴对齐语音编辑 ──→ audio → 合成视频
Edit Model Load ───────┼────────────────────→ model ────┤
LLM / 手写 edits JSON ─────────────────────→ edits ─────┘
```

1. **ASR 转写**：输入源音频，输出 `srt` / `timeline_json` / `asr_info`；
2. **编写修改列表**：只列要改的段，未列出的段原样保留原始音频采样；
3. **时间轴编辑**：输出与源音频**逐采样等长**的 `audio`、文本已更新的 `timeline_json` 和逐段 `edit_info` 报告。

## 修改列表（edits）格式

```json
[
  {"id": 1, "target_text": "我这些钱都是我自己攒的"},
  {"id": 4, "target_text": "想啥呢"}
]
```

- `id` 对应时间轴里的段号（ASR 输出 `index` 从 0 起，段号 = index + 1）；
- `source_text` 缺省取时间轴该段文本；`target_text` 留空表示删除该段（槽位填静音）；
- 编辑指令自动生成：对源/目标文本做 diff，只把**变化的词**包进 `<sub>` 标签，未变的词保持原声（中文按字、英文按词），最大限度保留原说话人音色与韵律；
- 可选 `instruction` 字段：手写官方标签指令（`<sub>` / `<del>` / `<ins>` / `<emo>` 等）时原样透传，跳过自动生成。

## 时长拟合（fit_mode）

生成段时长与原时间槽不符时的处理策略：

| 模式 | 行为 | 适用 |
|---|---|---|
| `speed`（默认） | **保音高变速**（STFT → phase vocoder → iSTFT）塞回原槽，不产生夹子音 | 通用；偏离超 30% 时报告给出警告 |
| `pad_trim` | 原速，短补静音、长截断 | 新文本更短、追求零失真 |
| `none` | 原速不截断，允许占用后续静音间隙，但不侵入下一段语音 | 段后间隙充裕 |

其他参数：

- `crossfade_ms`（默认 20）：拼接边界交叉淡化，消除爆音；有背景音接缝感时可调到 50–100；
- `use_xvector`：原说话人引导，默认 `auto`；
- 每段 seed = seed + 段序号，结果可复现。

## ASR 节点说明

- ASR 模型：**Qwen/Qwen3-ASR-1.7B-hf**（锁定 revision，逐文件 SHA-256 校验），识别质量优于 0.6B；
- 时间戳：Qwen3-ForcedAligner-0.6B（同样锁定版本校验）；
- 识别语言：auto / Chinese / English / Cantonese / Japanese / Korean；
- 切分参数（高级选项）：
  - `segment_gap_ms`（默认 650）：词间静音超过此值切一条字幕；**快语速口播建议 250–400**；
  - `max_segment_ms`（默认 12000）：无停顿时的强制切分上限；
  - `punctuation_min_ms`（默认 1200）：句末标点切条的最短段长，0 表示遇标点即切；
- 说话人分离：连接 **Edit Model Load** 输出（CAM++ 编码器在 edit 模型目录内），支持指定人数或自动聚类。

## 模型位置

| 模型 | 位置 | 获取方式 |
|---|---|---|
| dots.tts.edit | `ComfyUI/models/TTS/dots.tts/dots.tts.edit/` | 手动放置；加载时按 `manifests/dots_tts_models.json` 校验 |
| Qwen3-ASR-1.7B-hf | HuggingFace 缓存（`HF_HOME`，默认 `~/.cache/huggingface`） | 首次运行自动下载（约 4GB），或 `huggingface-cli download Qwen/Qwen3-ASR-1.7B-hf` |
| Qwen3-ForcedAligner-0.6B-hf | 同上 | 首次运行自动下载（约 1.8GB） |

## 安装

1. 将本目录放入 `ComfyUI/custom_nodes/`；
2. 安装依赖：`pip install -r requirements.txt`；
3. 环境要求：Python ≥ 3.10，**transformers ≥ 5.13**（Qwen3-ASR 原生支持），accelerate（`device_map` 加载必需），torch / torchaudio 由 ComfyUI 提供；
4. 重启 ComfyUI。

"""ZNGB dots.tts nodes: Edit model loader, sampling, timeline editing, and ASR."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from comfy_api.v0_0_2 import ComfyExtension, io, ui

from .runtime.edit_adapter import (
    ModelHandle,
    SamplingConfig,
    model_fingerprint,
    model_options,
    register_model_paths,
    resolve_model,
    run_timeline_edit_inference,
    validate_model,
)
from .runtime.model_catalog import ModelCatalog
from .runtime.transcription_adapter import run_transcription

LOGGER = logging.getLogger("comfyui_zngb_dotstts")
CATEGORY = "ZNGBNodes/Audio/dots.tts"
EditModelType = io.Custom("ZNGB_DOTS_TTS_EDIT_MODEL")
SamplingType = io.Custom("ZNGB_DOTS_TTS_SAMPLING")


class ZNGBDotsTTSEditModelLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        options = model_options(runtime="edit")
        return io.Schema(
            node_id="ZNGB_DotsTTS_EditModelLoader",
            display_name="dots.tts Edit Model Load",
            category=CATEGORY,
            search_aliases=["dots.tts.edit", "speech edit", "语音编辑"],
            description="发现并校验官方 dots.tts.edit；权重在首次编辑时惰性加载。",
            inputs=[
                io.Combo.Input(
                    "model_name",
                    display_name="编辑模型",
                    options=options,
                    default=options[0],
                ),
                io.Combo.Input(
                    "precision",
                    display_name="精度",
                    options=["bfloat16", "float32"],
                    default="bfloat16",
                ),
                io.Boolean.Input(
                    "optimize",
                    display_name="Torch Compile 加速",
                    default=False,
                    tooltip="默认关闭；首次编译很慢，失败时请关闭。",
                ),
                io.Boolean.Input(
                    "release_after_run",
                    display_name="编辑后释放模型",
                    default=False,
                    advanced=True,
                ),
                io.Boolean.Input(
                    "verify_hashes",
                    display_name="完整 SHA-256 校验",
                    default=False,
                    advanced=True,
                ),
                io.String.Input(
                    "custom_model_path",
                    display_name="自定义编辑模型绝对路径",
                    default="",
                    optional=True,
                    advanced=True,
                ),
            ],
            outputs=[
                EditModelType.Output("model", display_name="dots.tts Edit 模型"),
                io.String.Output("model_info", display_name="模型信息 JSON"),
            ],
        )

    @classmethod
    def fingerprint_inputs(
        cls,
        model_name: str,
        precision: str,
        optimize: bool,
        release_after_run: bool,
        verify_hashes: bool,
        custom_model_path: str = "",
    ) -> str:
        try:
            key, path = resolve_model(model_name, custom_model_path)
            return model_fingerprint(key, path)
        except Exception as exc:
            return f"missing:{model_name}:{custom_model_path}:{exc}"

    @classmethod
    def validate_inputs(
        cls, model_name: str, custom_model_path: str = "", **kwargs
    ) -> bool | str:
        if model_name is None or custom_model_path is None:
            return True
        try:
            key, _path = resolve_model(model_name, custom_model_path)
            if ModelCatalog.load().get(key).runtime != "edit":
                return "请选择 dots.tts.edit 模型。"
            return True
        except Exception as exc:
            return str(exc)

    @classmethod
    def execute(
        cls,
        model_name: str,
        precision: str,
        optimize: bool,
        release_after_run: bool,
        verify_hashes: bool,
        custom_model_path: str = "",
    ) -> io.NodeOutput:
        key, model_dir = resolve_model(model_name, custom_model_path)
        artifact = ModelCatalog.load().get(key)
        if artifact.runtime != "edit":
            raise ValueError("请选择 dots.tts.edit 模型。")
        report = validate_model(key, model_dir, check_hashes=verify_hashes)
        if not report.valid:
            raise RuntimeError(json.dumps(report.as_dict(), ensure_ascii=False))
        handle = ModelHandle(
            model_key=key,
            model_dir=Path(model_dir),
            precision=precision,
            optimize=bool(optimize),
            release_after_run=bool(release_after_run),
            content_fingerprint=model_fingerprint(key, model_dir),
        )
        info = {
            "model_key": key,
            "repo_id": artifact.repo_id,
            "revision": artifact.revision,
            "runtime": artifact.runtime,
            "directory": str(model_dir),
            "precision": precision,
            "optimize": bool(optimize),
        }
        return io.NodeOutput(handle, json.dumps(info, ensure_ascii=False, indent=2))


class ZNGBDotsTTSSampling(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ZNGB_DotsTTS_Sampling",
            display_name="dots.tts Sampling Settings",
            category=CATEGORY,
            description="配置采样参数；连接后覆盖编辑节点上的同名参数。",
            inputs=[
                io.Combo.Input(
                    "ode_method",
                    display_name="ODE 方法",
                    options=["euler", "midpoint", "rk4"],
                    default="euler",
                ),
                io.Int.Input(
                    "num_steps", display_name="NFE / Steps", default=10, min=1, max=32
                ),
                io.Float.Input(
                    "guidance_scale",
                    display_name="CFG",
                    default=1.2,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                ),
                io.Float.Input(
                    "speaker_scale",
                    display_name="音色强度",
                    default=1.5,
                    min=0.0,
                    max=3.0,
                    step=0.05,
                ),
                io.Boolean.Input(
                    "normalize_text",
                    display_name="文本归一化（需可选依赖）",
                    default=False,
                ),
                io.Int.Input(
                    "max_generate_length",
                    display_name="最大音频 Patch",
                    default=500,
                    min=32,
                    max=1024,
                    advanced=True,
                ),
            ],
            outputs=[SamplingType.Output("sampling", display_name="采样配置")],
        )

    @classmethod
    def execute(
        cls,
        ode_method: str,
        num_steps: int,
        guidance_scale: float,
        speaker_scale: float,
        normalize_text: bool,
        max_generate_length: int,
    ) -> io.NodeOutput:
        return io.NodeOutput(
            SamplingConfig(
                ode_method=ode_method,
                num_steps=int(num_steps),
                guidance_scale=float(guidance_scale),
                speaker_scale=float(speaker_scale),
                normalize_text=bool(normalize_text),
                max_generate_length=int(max_generate_length),
            )
        )


class ZNGBDotsTTSTimelineEdit(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ZNGB_DotsTTS_TimelineEdit",
            display_name="dots.tts Transcript-Grounded Speech Editing",
            category=CATEGORY,
            essentials_category="Audio",
            search_aliases=["timeline edit", "对齐编辑", "视频配音修改"],
            description=(
                "按源时间轴只重生成被修改的字幕段并塞回原时间槽，"
                "未修改段与间隙保留原采样，输出总时长与源音频一致，可直接对齐视频。"
            ),
            inputs=[
                EditModelType.Input("model", display_name="dots.tts Edit 模型"),
                io.Audio.Input("source_audio", display_name="原始音频"),
                io.String.Input(
                    "timeline",
                    display_name="源时间轴（JSON / SRT）",
                    multiline=True,
                    default="",
                    tooltip="可直接连接 ASR 节点的时间轴 JSON 输出，也支持 SRT 文本。",
                ),
                io.String.Input(
                    "edits",
                    display_name="修改列表 JSON",
                    multiline=True,
                    default='[{"id": 1, "target_text": "恩来"}]',
                    tooltip=(
                        '只列要修改的段：[{"id": 1, "target_text": "新文本"}]。'
                        "source_text 缺省取时间轴文本，instruction 缺省自动生成；"
                        "target_text 留空表示删除该段（槽位填静音）。"
                    ),
                ),
                io.Combo.Input(
                    "fit_mode",
                    display_name="时长拟合",
                    options=["speed", "pad_trim", "none"],
                    default="speed",
                    tooltip=(
                        "speed：保音高变速塞回原时间槽；pad_trim：补静音或截断；"
                        "none：保持原速，允许占用后续间隙但不侵入下一段。"
                    ),
                ),
                io.Int.Input(
                    "crossfade_ms",
                    display_name="边界淡接（毫秒）",
                    default=20,
                    min=0,
                    max=200,
                ),
                io.Combo.Input(
                    "use_xvector",
                    display_name="原说话人引导",
                    options=["auto", "on", "off"],
                    default="auto",
                ),
                io.Int.Input(
                    "seed",
                    display_name="seed",
                    default=42,
                    min=0,
                    max=0xFFFFFFFF,
                    control_after_generate=True,
                ),
                io.Float.Input(
                    "speaker_scale",
                    display_name="说话人引导强度",
                    default=1.5,
                    min=0.0,
                    max=5.0,
                    step=0.05,
                ),
                io.Int.Input(
                    "num_steps",
                    display_name="采样步数",
                    default=10,
                    min=1,
                    max=64,
                ),
                io.Float.Input(
                    "guidance_scale",
                    display_name="CFG",
                    default=1.2,
                    min=0.0,
                    max=10.0,
                    step=0.05,
                ),
                SamplingType.Input(
                    "sampling",
                    display_name="采样配置（可选，连接后覆盖上方参数）",
                    optional=True,
                ),
            ],
            outputs=[
                io.Audio.Output("audio", display_name="对齐音频"),
                io.String.Output("timeline_json", display_name="更新时间轴 JSON"),
                io.String.Output("edit_info", display_name="编辑报告 JSON"),
            ],
        )

    @classmethod
    def validate_inputs(
        cls,
        timeline: str,
        edits: str,
        fit_mode: str,
        crossfade_ms: int,
        use_xvector: str,
        speaker_scale: float,
        num_steps: int,
        guidance_scale: float,
        **kwargs,
    ) -> bool | str:
        if any(
            value is None
            for value in (
                timeline,
                edits,
                fit_mode,
                crossfade_ms,
                use_xvector,
                speaker_scale,
                num_steps,
                guidance_scale,
            )
        ):
            return True
        if not str(timeline).strip():
            return "源时间轴不能为空。"
        if fit_mode not in {"speed", "pad_trim", "none"}:
            return "时长拟合必须为 speed、pad_trim 或 none。"
        if not 0 <= int(crossfade_ms) <= 200:
            return "边界淡接必须在 0–200 毫秒。"
        if use_xvector not in {"auto", "on", "off"}:
            return "原说话人引导必须为 auto、on 或 off。"
        if not 0.0 <= float(speaker_scale) <= 5.0:
            return "说话人引导强度必须在 0–5。"
        if not 1 <= int(num_steps) <= 64:
            return "采样步数必须在 1–64。"
        if not 0.0 <= float(guidance_scale) <= 10.0:
            return "CFG 必须在 0–10。"
        from .runtime.timeline_edit import parse_edits, parse_timeline_text

        try:
            cues = parse_timeline_text(str(timeline))
            parse_edits(str(edits), cues)
        except (ValueError, KeyError) as exc:
            return f"时间轴或修改列表无效：{exc}"
        return True

    @classmethod
    def execute(
        cls,
        model: ModelHandle,
        source_audio: dict,
        timeline: str,
        edits: str,
        fit_mode: str,
        crossfade_ms: int,
        use_xvector: str,
        seed: int,
        speaker_scale: float,
        num_steps: int,
        guidance_scale: float,
        sampling: SamplingConfig | None = None,
    ) -> io.NodeOutput:
        selected = sampling or SamplingConfig(
            num_steps=int(num_steps),
            guidance_scale=float(guidance_scale),
            speaker_scale=float(speaker_scale),
        )
        audio, timeline_json, info = run_timeline_edit_inference(
            handle=model,
            source_audio=source_audio,
            timeline=timeline,
            edits=edits,
            fit_mode=fit_mode,
            crossfade_ms=int(crossfade_ms),
            use_xvector=use_xvector,
            seed=int(seed),
            speaker_scale=float(selected.speaker_scale),
            num_steps=int(selected.num_steps),
            guidance_scale=float(selected.guidance_scale),
            ode_method=selected.ode_method,
            max_generate_length=int(selected.max_generate_length),
        )
        return io.NodeOutput(
            audio,
            timeline_json,
            json.dumps(info, ensure_ascii=False, indent=2),
        )


class ZNGBDotsTTSTranscribe(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="ZNGB_DotsTTS_Transcribe",
            display_name="dots.tts ASR Transcription & Speaker Diarization",
            category=CATEGORY,
            essentials_category="Audio",
            search_aliases=["ASR", "transcribe", "diarization", "自动字幕"],
            description=(
                "使用 Qwen3-ASR-1.7B + ForcedAligner 生成时间戳；"
                "可连接 dots.tts Edit 模型，用 CAM++ 进行本地说话人分离。"
            ),
            inputs=[
                io.Audio.Input("audio", display_name="待转写音频"),
                io.Combo.Input(
                    "language",
                    display_name="识别语言",
                    options=[
                        "auto",
                        "Chinese",
                        "English",
                        "Cantonese",
                        "Japanese",
                        "Korean",
                    ],
                    default="auto",
                ),
                io.Boolean.Input("diarize", display_name="说话人分离", default=False),
                io.Int.Input(
                    "speaker_count",
                    display_name="说话人数（0=自动）",
                    default=0,
                    min=0,
                    max=32,
                ),
                io.Float.Input(
                    "similarity_threshold",
                    display_name="同一说话人相似度阈值",
                    default=0.72,
                    min=0.4,
                    max=0.95,
                    step=0.01,
                ),
                io.Int.Input(
                    "segment_gap_ms",
                    display_name="停顿切分阈值（毫秒）",
                    default=650,
                    min=100,
                    max=5000,
                    step=50,
                    tooltip="词间静音超过此值就切一条字幕；语速快的带货口播建议 250–400。",
                    advanced=True,
                ),
                io.Int.Input(
                    "max_segment_ms",
                    display_name="单条最大时长（毫秒）",
                    default=12000,
                    min=1000,
                    max=60000,
                    step=500,
                    tooltip="无停顿时的强制切分上限；调小可避免长句吞掉多个语义段。",
                    advanced=True,
                ),
                io.Int.Input(
                    "punctuation_min_ms",
                    display_name="标点切分最小时长（毫秒）",
                    default=1200,
                    min=0,
                    max=10000,
                    step=100,
                    tooltip="句末标点（。！？；）且段长超过此值时切条；0 表示遇标点即切。",
                    advanced=True,
                ),
                io.Boolean.Input(
                    "release_after_run",
                    display_name="转写后释放 ASR 显存",
                    default=True,
                    advanced=True,
                ),
                io.Combo.Input(
                    "device",
                    display_name="ASR 设备",
                    options=["cuda:0", "cpu"],
                    default="cuda:0",
                    advanced=True,
                ),
                EditModelType.Input(
                    "speaker_model",
                    display_name="说话人编码模型",
                    optional=True,
                ),
            ],
            outputs=[
                io.String.Output("srt", display_name="SRT 字幕"),
                io.String.Output("timeline_json", display_name="时间轴 JSON"),
                io.String.Output("asr_info", display_name="ASR 报告 JSON"),
            ],
            is_output_node=True,
        )

    @classmethod
    def validate_inputs(
        cls,
        speaker_count: int,
        similarity_threshold: float,
        diarize: bool,
        speaker_model: ModelHandle | None = None,
        **kwargs,
    ) -> bool | str:
        if any(
            value is None
            for value in (speaker_count, similarity_threshold, diarize)
        ):
            return True
        if not 0 <= int(speaker_count) <= 32:
            return "说话人数必须为 0（自动）或 1–32。"
        if not 0.4 <= float(similarity_threshold) <= 0.95:
            return "说话人相似度阈值必须在 0.4–0.95。"
        if diarize and speaker_model is None:
            return "启用说话人分离时必须连接 dots.tts Edit 模型。"
        return True

    @classmethod
    def execute(
        cls,
        audio: dict,
        language: str,
        diarize: bool,
        speaker_count: int,
        similarity_threshold: float,
        release_after_run: bool,
        device: str,
        speaker_model: ModelHandle | None = None,
        segment_gap_ms: int = 650,
        max_segment_ms: int = 12000,
        punctuation_min_ms: int = 1200,
    ) -> io.NodeOutput:
        report = run_transcription(
            audio,
            language=None if language == "auto" else language,
            diarize=bool(diarize),
            speaker_count=int(speaker_count),
            similarity_threshold=float(similarity_threshold),
            device=device,
            speaker_model=speaker_model,
            release_after_run=bool(release_after_run),
            segment_gap_ms=int(segment_gap_ms),
            max_segment_ms=int(max_segment_ms),
            punctuation_min_ms=int(punctuation_min_ms),
        )
        timeline_json = json.dumps(
            {
                "schema_version": 1,
                "kind": "dots-tts-timeline",
                "cues": report["segments"],
            },
            ensure_ascii=False,
            indent=2,
        )
        report_json = json.dumps(report, ensure_ascii=False, indent=2)
        return io.NodeOutput(
            report["srt"],
            timeline_json,
            report_json,
            ui=ui.PreviewText(report["srt"]),
        )


class ZNGBDotsTTSExtension(ComfyExtension):
    async def on_load(self) -> None:
        register_model_paths()
        LOGGER.info("Loaded comfyui_zngb_dotstts")

    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [
            ZNGBDotsTTSEditModelLoader,
            ZNGBDotsTTSTimelineEdit,
            ZNGBDotsTTSSampling,
            ZNGBDotsTTSTranscribe,
        ]


async def comfy_entrypoint() -> ZNGBDotsTTSExtension:
    return ZNGBDotsTTSExtension()
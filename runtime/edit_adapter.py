"""Timeline-anchored speech editing on the vendored dots.tts edit runtime."""

from __future__ import annotations

import threading

from .audio_adapter import edit_source_audio_file, normalize_output_audio
from .model_catalog import ModelCatalog
from .model_store import model_fingerprint, model_options, register_model_paths, resolve_model, validate_model
from .runtime_manager import RuntimeManager, RuntimeSpec
from .timeline import timeline_document
from .timeline_edit import (
    CueEdit,
    FitMode,
    assemble_timeline_audio,
    parse_edits,
    parse_timeline_text,
)
from .types import ModelHandle, SamplingConfig

_MANAGER = RuntimeManager()
_LOCK = threading.RLock()


def run_timeline_edit_inference(
    *,
    handle: ModelHandle,
    source_audio: dict,
    timeline: str,
    edits: str,
    fit_mode: FitMode,
    crossfade_ms: int,
    use_xvector: str,
    seed: int,
    speaker_scale: float,
    num_steps: int,
    guidance_scale: float,
    ode_method: str = "euler",
    max_generate_length: int = 500,
) -> tuple[dict, str, dict]:
    artifact = ModelCatalog.load().get(handle.model_key)
    if artifact.runtime != "edit":
        raise ValueError("时间轴语音编辑必须使用 dots.tts.edit 模型。")
    if use_xvector not in {"auto", "on", "off"}:
        raise ValueError("use_xvector 必须为 auto、on 或 off。")
    if fit_mode not in {"speed", "pad_trim", "none"}:
        raise ValueError("fit_mode 必须为 speed、pad_trim 或 none。")
    cues = parse_timeline_text(timeline)
    cue_edits = parse_edits(edits, cues)
    waveform = source_audio.get("waveform")
    sample_rate = int(source_audio.get("sample_rate", 0))
    if waveform is None or sample_rate <= 0:
        raise ValueError("ComfyUI AUDIO 必须包含 waveform 和 sample_rate。")
    source = waveform.detach().float().cpu()
    if source.ndim == 3:
        source = source[0]
    if source.ndim == 1:
        source = source.unsqueeze(0)
    if source.ndim != 2:
        raise ValueError(f"不支持的 AUDIO 形状：{tuple(waveform.shape)}")
    mode: bool | str = {"on": True, "off": False, "auto": "auto"}[use_xvector]
    spec = RuntimeSpec(
        model_name_or_path=str(handle.model_dir),
        precision=handle.precision,
        optimize=handle.optimize,
        max_generate_length=int(max_generate_length),
        warmup_on_optimize=handle.optimize,
        runtime_kind="edit",
        content_fingerprint=handle.content_fingerprint,
    )
    edit_index = {cue_id: index for index, cue_id in enumerate(sorted(cue_edits))}

    def generate(edit: CueEdit, segment):
        segment_audio = {
            "waveform": segment.unsqueeze(0),
            "sample_rate": sample_rate,
        }
        segment_seed = (int(seed) + edit_index[edit.cue_id]) & 0xFFFFFFFF
        with edit_source_audio_file(segment_audio) as source_path:
            result = _MANAGER.generate_edit(
                spec,
                seed=segment_seed,
                source_audio_path=str(source_path),
                instruction=edit.instruction,
                source_text=edit.source_text or None,
                target_text=edit.target_text or None,
                use_xvector=mode,
                speaker_scale=float(speaker_scale),
                ode_method=ode_method,
                num_steps=int(num_steps),
                guidance_scale=float(guidance_scale),
            )
        generated = result["audio"].detach().float().cpu()
        if generated.ndim == 3:
            generated = generated[0]
        if generated.ndim == 1:
            generated = generated.unsqueeze(0)
        output_rate = int(result["sample_rate"])
        if output_rate != sample_rate:
            from dots_tts.utils.audio import high_quality_resample

            generated = high_quality_resample(generated, output_rate, sample_rate)
        return generated

    with _LOCK:
        try:
            output, updated_cues, reports = assemble_timeline_audio(
                source,
                sample_rate,
                cues,
                cue_edits,
                generate,
                fit_mode=fit_mode,
                crossfade_ms=int(crossfade_ms),
            )
        finally:
            if handle.release_after_run:
                _MANAGER.release()
    audio = normalize_output_audio(output, sample_rate)
    info = {
        "model": artifact.repo_id,
        "model_key": artifact.key,
        "seed": int(seed),
        "sample_rate": sample_rate,
        "samples": int(output.shape[-1]),
        "source_samples": int(source.shape[-1]),
        "cue_count": len(cues),
        "edited_count": len(cue_edits),
        "fit_mode": fit_mode,
        "crossfade_ms": int(crossfade_ms),
        "segments": reports,
    }
    return audio, timeline_document(updated_cues, "json"), info


__all__ = [
    "ModelHandle",
    "SamplingConfig",
    "model_fingerprint",
    "model_options",
    "register_model_paths",
    "resolve_model",
    "run_timeline_edit_inference",
    "validate_model",
]
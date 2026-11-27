"""In-process Qwen3-ASR transcription for comfyui_zngb_dotstts."""

from __future__ import annotations

import threading
from typing import Any

from .audio_adapter import prompt_audio_file
from .transcription import (
    DEFAULT_ALIGNER_MODEL,
    DEFAULT_ALIGNER_REVISION,
    DEFAULT_ASR_MODEL,
    DEFAULT_ASR_REVISION,
    QwenAsrEngine,
)
from .types import ModelHandle

_LOCK = threading.RLock()
_ENGINE: QwenAsrEngine | None = None
_ENGINE_KEY: tuple[Any, ...] | None = None


def run_transcription(
    audio: dict,
    *,
    language: str | None = None,
    diarize: bool = True,
    speaker_count: int = 0,
    similarity_threshold: float = 0.72,
    device: str = "cuda:0",
    speaker_model: ModelHandle | None = None,
    release_after_run: bool = True,
    segment_gap_ms: int = 650,
    max_segment_ms: int = 12_000,
    punctuation_min_ms: int = 1_200,
) -> dict[str, Any]:
    global _ENGINE, _ENGINE_KEY
    key = (DEFAULT_ASR_MODEL, DEFAULT_ASR_REVISION, device)
    if diarize and speaker_model is None:
        raise ValueError("启用说话人分离时必须连接 dots.tts 模型。")
    with _LOCK, prompt_audio_file(audio) as path:
        try:
            if _ENGINE is None or _ENGINE_KEY != key:
                if _ENGINE is not None:
                    _ENGINE.release()
                _ENGINE = QwenAsrEngine(
                    DEFAULT_ASR_MODEL,
                    model_revision=DEFAULT_ASR_REVISION,
                    aligner_name_or_path=DEFAULT_ALIGNER_MODEL,
                    aligner_revision=DEFAULT_ALIGNER_REVISION,
                    device=device,
                )
                _ENGINE_KEY = key
            result = _ENGINE.transcribe(
                path,
                language=(language or "").strip() or None,
                diarize=bool(diarize),
                speaker_count=int(speaker_count),
                speaker_model_dir=(
                    speaker_model.model_dir if speaker_model is not None else None
                ),
                speaker_similarity_threshold=float(similarity_threshold),
                segment_gap_ms=int(segment_gap_ms),
                max_segment_ms=int(max_segment_ms),
                punctuation_min_ms=int(punctuation_min_ms),
            )
            return result.as_dict()
        finally:
            if release_after_run:
                release_transcription()


def release_transcription() -> bool:
    global _ENGINE, _ENGINE_KEY
    with _LOCK:
        engine = _ENGINE
        _ENGINE = None
        _ENGINE_KEY = None
        if engine is not None:
            engine.release()
            return True
        return False


__all__ = ["release_transcription", "run_transcription"]
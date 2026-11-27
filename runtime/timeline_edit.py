"""Timeline-anchored speech editing: regenerate only changed cues in place."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, replace
from typing import Any, Callable, Literal

from .subtitles import SubtitleCue, parse_subtitles
from .timeline import rows_to_cues

FitMode = Literal["speed", "pad_trim", "none"]


@dataclass(frozen=True)
class CueEdit:
    cue_id: str
    source_text: str
    target_text: str
    instruction: str


def parse_timeline_text(text: str) -> tuple[SubtitleCue, ...]:
    stripped = text.strip()
    if not stripped:
        raise ValueError("时间轴不能为空。")
    if stripped[0] in "[{":
        value = json.loads(stripped)
        raw_cues = value.get("cues", value) if isinstance(value, dict) else value
        cues = rows_to_cues(raw_cues)
    else:
        cues = parse_subtitles(stripped)
    for previous, current in zip(cues, cues[1:]):
        if current.start_ms < previous.end_ms:
            raise ValueError(
                f"时间轴第 {previous.cue_id} 段与第 {current.cue_id} 段重叠，"
                "无法按原时间槽对齐编辑。"
            )
    return cues


def _minimal_edit_parts(source: str, target: str) -> list[tuple[str, str, str]]:
    """Diff two transcripts into (op, source_part, target_part) runs.

    Only changed runs become edit tags; equal runs stay literal so the model
    keeps the original speech there instead of regenerating the whole cue.
    Runs are word-aligned for spaced scripts and tiny equal islands between
    edits are absorbed: the official renderer rewrites word-boundary
    whitespace around edit tags, so sub-word tags or 1-2 character literal
    islands break the transcript round trip.
    """
    import difflib
    import re

    def tokenize(text: str) -> list[str]:
        # Spaced scripts diff by word; CJK has no spaces so diff by character.
        if re.search(r"[A-Za-z]", text):
            return re.findall(r"\S+\s*|\s+", text)
        return list(text)

    source_tokens = tokenize(source)
    target_tokens = tokenize(target)
    parts: list[tuple[str, str, str]] = []
    matcher = difflib.SequenceMatcher(a=source_tokens, b=target_tokens, autojunk=False)
    for op, a0, a1, b0, b1 in matcher.get_opcodes():
        source_part = "".join(source_tokens[a0:a1])
        target_part = "".join(target_tokens[b0:b1])
        if op == "equal":
            parts.append(("equal", source_part, target_part))
        elif op == "delete":
            parts.append(("del", source_part, ""))
        elif op == "insert":
            parts.append(("ins", "", target_part))
        else:
            parts.append(("sub", source_part, target_part))
    merged: list[tuple[str, str, str]] = []
    index = 0
    while index < len(parts):
        op, source_part, target_part = parts[index]
        if op == "equal":
            merged.append(parts[index])
            index += 1
            continue
        source_run = source_part
        target_run = target_part
        index += 1
        while index < len(parts):
            next_op, next_source, next_target = parts[index]
            if next_op == "equal":
                island = next_source.strip()
                after = parts[index + 1] if index + 1 < len(parts) else None
                if after is None or after[0] == "equal" or len(island) > 2:
                    break
                source_run += next_source
                target_run += next_target
                index += 1
                next_op, next_source, next_target = parts[index]
            source_run += next_source
            target_run += next_target
            index += 1
        merged.append(("sub", source_run, target_run))
    return merged


def _render_instruction(parts: list[tuple[str, str, str]]) -> str:
    from dots_tts.data.edit_instruction import escape_text

    chunks: list[str] = []
    for op, source_part, target_part in parts:
        if op == "equal":
            chunks.append(escape_text(source_part))
        elif op == "del":
            chunks.append(f"<del>{escape_text(source_part)}</del>")
        elif op == "ins":
            chunks.append(f"<ins>{escape_text(target_part)}</ins>")
        else:
            chunks.append(
                f'<sub targ="{escape_text(target_part)}">'
                f"{escape_text(source_part)}</sub>"
            )
    return "".join(chunks)


def build_cue_instruction(source_text: str, target_text: str) -> str:
    from dots_tts.data.edit_instruction import (
        escape_text,
        render_source_text,
        render_target_text,
        validate_literal_text,
    )

    source = source_text.strip()
    target = target_text.strip()
    validate_literal_text(source, label="source_text")
    if not source:
        raise ValueError("被编辑段的原始转写不能为空。")
    if not target:
        return f"<del>{escape_text(source)}</del>"
    validate_literal_text(target, label="target_text")
    instruction = _render_instruction(_minimal_edit_parts(source, target))
    if (
        render_source_text(instruction).strip() == source
        and render_target_text(instruction).strip() == target
    ):
        return instruction
    # Word-boundary whitespace rewrites can still break the round trip (mostly
    # English inserts/deletes); fall back to one whole-cue replacement.
    return f'<sub targ="{escape_text(target)}">{escape_text(source)}</sub>'


def parse_edits(text: str, cues: tuple[SubtitleCue, ...]) -> dict[str, CueEdit]:
    stripped = text.strip()
    if not stripped:
        return {}
    value = json.loads(stripped)
    items = value.get("edits", value) if isinstance(value, dict) else value
    if not isinstance(items, list):
        raise ValueError("edits 必须是 JSON 数组。")
    by_id = {cue.cue_id: cue for cue in cues}
    edits: dict[str, CueEdit] = {}
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("edits 每一项必须是对象。")
        cue_id = str(item.get("id", item.get("cue_id", ""))).strip()
        if cue_id not in by_id:
            raise ValueError(f"edits 引用了时间轴中不存在的段 id：{cue_id!r}")
        if cue_id in edits:
            raise ValueError(f"edits 中段 id 重复：{cue_id!r}")
        cue = by_id[cue_id]
        source_text = str(item.get("source_text") or cue.text).strip()
        target_text = str(item.get("target_text") or "").strip()
        instruction = str(item.get("instruction") or "").strip()
        if not instruction:
            instruction = build_cue_instruction(source_text, target_text)
        edits[cue_id] = CueEdit(
            cue_id=cue_id,
            source_text=source_text,
            target_text=target_text,
            instruction=instruction,
        )
    return edits


def _resample_linear(waveform, target_samples: int):
    import torch

    generated_samples = int(waveform.shape[-1])
    positions = torch.linspace(
        0, generated_samples - 1, target_samples, dtype=torch.float32
    )
    left = positions.floor().long()
    right = (left + 1).clamp(max=generated_samples - 1)
    weight = (positions - left.to(torch.float32)).to(waveform.dtype)
    return waveform[..., left] * (1 - weight) + waveform[..., right] * weight


def _time_stretch(waveform, target_samples: int):
    """Pitch-preserving stretch via STFT -> phase vocoder -> iSTFT."""
    import torch
    import torchaudio.functional as AF

    generated_samples = int(waveform.shape[-1])
    n_fft = 1024
    hop = n_fft // 4
    # Segments shorter than one STFT window cannot be phase-vocoded; the
    # millisecond-scale linear trim there is inaudible anyway.
    if generated_samples < n_fft:
        return _resample_linear(waveform, target_samples)
    window = torch.hann_window(n_fft, dtype=waveform.dtype)
    spec = torch.stft(
        waveform,
        n_fft,
        hop_length=hop,
        window=window,
        center=True,
        return_complex=True,
    )
    rate = generated_samples / target_samples
    phase_advance = torch.linspace(
        0, math.pi * hop, spec.shape[-2], dtype=torch.float32
    )[..., None]
    stretched = AF.phase_vocoder(spec, rate, phase_advance)
    audio = torch.istft(
        stretched,
        n_fft,
        hop_length=hop,
        window=window,
        center=True,
    )
    # Frame-hop rounding leaves a small length error; the near-1.0 linear
    # trim keeps the exact sample count without audible pitch shift.
    if int(audio.shape[-1]) >= target_samples:
        return audio[..., :target_samples]
    return _resample_linear(audio, target_samples)


def fit_segment(waveform, target_samples: int, mode: FitMode):
    """Fit a [channels, samples] segment into exactly target_samples."""
    import torch

    target_samples = int(target_samples)
    generated_samples = int(waveform.shape[-1])
    if target_samples <= 0:
        return waveform[..., :0]
    if generated_samples == target_samples:
        return waveform
    if mode == "speed":
        if generated_samples == 0:
            return torch.zeros(
                waveform.shape[0], target_samples, dtype=waveform.dtype
            )
        return _time_stretch(waveform, target_samples)
    if mode == "pad_trim":
        if generated_samples >= target_samples:
            return waveform[..., :target_samples]
        padding = torch.zeros(
            waveform.shape[0],
            target_samples - generated_samples,
            dtype=waveform.dtype,
        )
        return torch.cat([waveform, padding], dim=-1)
    raise ValueError(f"未知 fit_mode：{mode!r}")


def _apply_crossfade(output, start: int, segment, fade_samples: int) -> None:
    import torch

    length = int(segment.shape[-1])
    fade = min(int(fade_samples), length // 2)
    if fade <= 0:
        output[..., start : start + length] = segment
        return
    ramp = torch.linspace(0.0, 1.0, fade + 2, dtype=segment.dtype)[1:-1]
    body = segment.clone()
    body[..., :fade] *= ramp
    body[..., -fade:] *= ramp.flip(0)
    head = output[..., start : start + fade]
    tail = output[..., start + length - fade : start + length]
    output[..., start : start + fade] = head * ramp.flip(0) + body[..., :fade]
    output[..., start + length - fade : start + length] = (
        tail * ramp + body[..., -fade:]
    )
    output[..., start + fade : start + length - fade] = body[..., fade:-fade]


def assemble_timeline_audio(
    source_waveform,
    sample_rate: int,
    cues: tuple[SubtitleCue, ...],
    edits: dict[str, CueEdit],
    generate: Callable[[CueEdit, Any], Any],
    *,
    fit_mode: FitMode = "speed",
    crossfade_ms: int = 20,
) -> tuple[Any, tuple[SubtitleCue, ...], list[dict[str, Any]]]:
    """Rebuild audio with edited cues fitted back into their original slots.

    ``generate(edit, segment_waveform)`` returns a replacement [channels,
    samples] waveform at ``sample_rate``. Untouched cues and inter-cue gaps
    keep the original samples, so the output length always matches the source.
    """
    import torch

    total_samples = int(source_waveform.shape[-1])
    sample_rate = int(sample_rate)
    output = source_waveform.clone()
    fade_samples = max(0, int(crossfade_ms)) * sample_rate // 1000
    updated_cues: list[SubtitleCue] = []
    reports: list[dict[str, Any]] = []
    for cue in cues:
        start = cue.start_ms * sample_rate // 1000
        end = min(cue.end_ms * sample_rate // 1000, total_samples)
        slot_samples = end - start
        edit = edits.get(cue.cue_id)
        if edit is None or slot_samples <= 0:
            updated_cues.append(cue)
            continue
        segment = source_waveform[..., start:end]
        generated = generate(edit, segment)
        generated_samples = int(generated.shape[-1])
        stretch = generated_samples / slot_samples
        if fit_mode == "none":
            limit = total_samples
            for following in cues:
                if following.start_ms >= cue.end_ms:
                    limit = min(limit, following.start_ms * sample_rate // 1000)
            allowed = max(slot_samples, limit - start)
            replacement = fit_segment(generated, allowed, "pad_trim")
        else:
            replacement = fit_segment(generated, slot_samples, fit_mode)
        _apply_crossfade(output, start, replacement, fade_samples)
        updated_cues.append(replace(cue, text=edit.target_text))
        reports.append(
            {
                "id": cue.cue_id,
                "start_ms": cue.start_ms,
                "end_ms": cue.end_ms,
                "slot_ms": cue.end_ms - cue.start_ms,
                "source_text": edit.source_text,
                "target_text": edit.target_text,
                "instruction": edit.instruction,
                "generated_samples": generated_samples,
                "slot_samples": slot_samples,
                "stretch_ratio": round(stretch, 4),
                "fit_mode": fit_mode,
                "warning": (
                    "生成时长偏离原时间槽超过 30%，建议调整措辞"
                    if fit_mode == "speed" and abs(stretch - 1.0) > 0.3
                    else None
                ),
            }
        )
    return output, tuple(updated_cues), reports


__all__ = [
    "CueEdit",
    "FitMode",
    "assemble_timeline_audio",
    "build_cue_instruction",
    "fit_segment",
    "parse_edits",
    "parse_timeline_text",
]
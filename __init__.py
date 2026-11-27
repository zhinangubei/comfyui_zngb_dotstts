"""
@title: comfyui_zngb_dotstts
@nickname: dots.tts · ZNGB
@description: dots.tts Edit model loading, sampling settings, and timeline-anchored speech editing.
"""

import sys
from pathlib import Path

_NODE_ROOT = Path(__file__).resolve().parent
if str(_NODE_ROOT) not in sys.path:
    # The vendored upstream uses absolute ``dots_tts`` imports.
    sys.path.insert(0, str(_NODE_ROOT))

from .nodes import comfy_entrypoint

__all__ = ["comfy_entrypoint"]
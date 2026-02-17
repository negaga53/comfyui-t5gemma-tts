"""
ComfyUI custom node package: T5Gemma-TTS

Multilingual text-to-speech with voice cloning and duration control,
powered by the T5Gemma-TTS model.

https://github.com/Aratako/T5Gemma-TTS
"""

from .nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

__all__ = ["NODE_CLASS_MAPPINGS", "NODE_DISPLAY_NAME_MAPPINGS"]

WEB_DIRECTORY = None

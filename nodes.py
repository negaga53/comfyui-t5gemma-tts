"""
ComfyUI custom nodes for T5Gemma-TTS text-to-speech synthesis.

Nodes:
  - T5GemmaTTS_ModelLoader:    Load model & tokenizers
  - T5GemmaTTS_Generate:       Generate speech from text
"""

import logging
import os
import tempfile

import numpy as np
import torch
import torchaudio

from . import tts_engine

logger = logging.getLogger("T5GemmaTTS")


# ═══════════════════════════════════════════════════════════════════════════
# Node 1: Model Loader
# ═══════════════════════════════════════════════════════════════════════════

class T5GemmaTTS_ModelLoader:
    """Load a T5Gemma-TTS model (HuggingFace format) and all required tokenizers."""

    _cached_resources = None
    _cached_key = None

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model_dir": ("STRING", {
                    "default": "Aratako/T5Gemma-TTS-2b-2b",
                    "tooltip": "HuggingFace repo ID or local path to the model",
                }),
                "device": (["auto", "cuda", "cpu"], {
                    "default": "auto",
                    "tooltip": "Device for model inference",
                }),
            },
            "optional": {
                "xcodec2_model_name": ("STRING", {
                    "default": "",
                    "tooltip": "Override XCodec2 model name (blank = use config default)",
                }),
                "use_torch_compile": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Apply torch.compile for faster repeat inference (CUDA only)",
                }),
                "cpu_codec": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Run XCodec2 audio codec on CPU to save ~3.5 GB VRAM",
                }),
                "cpu_whisper": ("BOOLEAN", {
                    "default": False,
                    "tooltip": "Run Whisper transcription on CPU to save ~5 GB VRAM",
                }),
            },
        }

    RETURN_TYPES = ("T5GEMMA_MODEL",)
    RETURN_NAMES = ("model",)
    FUNCTION = "load_model"
    CATEGORY = "audio/tts"
    DESCRIPTION = "Load a T5Gemma-TTS model and tokenizers for text-to-speech generation."

    def load_model(
        self,
        model_dir: str,
        device: str = "auto",
        xcodec2_model_name: str = "",
        use_torch_compile: bool = False,
        cpu_codec: bool = False,
        cpu_whisper: bool = False,
    ):
        xcodec2 = xcodec2_model_name.strip() if xcodec2_model_name else None

        # Simple caching — avoid reloading if same config
        cache_key = (model_dir, device, xcodec2, use_torch_compile, cpu_codec, cpu_whisper)
        if T5GemmaTTS_ModelLoader._cached_key == cache_key and T5GemmaTTS_ModelLoader._cached_resources is not None:
            logger.info("Using cached T5Gemma-TTS model.")
            return (T5GemmaTTS_ModelLoader._cached_resources,)

        resources = tts_engine.load_model(
            model_dir=model_dir,
            device_preference=device,
            xcodec2_model_name=xcodec2 or None,
            use_torch_compile=use_torch_compile,
            cpu_codec=cpu_codec,
            cpu_whisper=cpu_whisper,
        )

        T5GemmaTTS_ModelLoader._cached_resources = resources
        T5GemmaTTS_ModelLoader._cached_key = cache_key

        return (resources,)


# ═══════════════════════════════════════════════════════════════════════════
# Node 2: TTS Generate
# ═══════════════════════════════════════════════════════════════════════════

class T5GemmaTTS_Generate:
    """Generate speech audio from text using a loaded T5Gemma-TTS model."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("T5GEMMA_MODEL", {
                    "tooltip": "T5Gemma-TTS model from the ModelLoader node",
                }),
                "target_text": ("STRING", {
                    "multiline": True,
                    "default": "Hello, this is a test of the text to speech system.",
                    "tooltip": "Text to synthesize into speech",
                }),
                "top_k": ("INT", {
                    "default": 30,
                    "min": 1,
                    "max": 200,
                    "step": 1,
                    "tooltip": "Top-k sampling parameter",
                }),
                "top_p": ("FLOAT", {
                    "default": 0.9,
                    "min": 0.0,
                    "max": 1.0,
                    "step": 0.01,
                    "tooltip": "Top-p (nucleus) sampling parameter",
                }),
                "temperature": ("FLOAT", {
                    "default": 0.8,
                    "min": 0.01,
                    "max": 2.0,
                    "step": 0.01,
                    "tooltip": "Sampling temperature — lower = more deterministic",
                }),
                "seed": ("INT", {
                    "default": 1,
                    "min": 0,
                    "max": 2**31 - 1,
                    "tooltip": "Random seed for reproducibility",
                }),
            },
            "optional": {
                "reference_audio": ("AUDIO", {
                    "tooltip": "Reference audio for voice cloning (optional)",
                }),
                "reference_text": ("STRING", {
                    "default": "",
                    "multiline": True,
                    "tooltip": "Transcript of reference audio (leave blank to auto-transcribe via Whisper)",
                }),
                "target_duration": ("FLOAT", {
                    "default": 0.0,
                    "min": 0.0,
                    "max": 120.0,
                    "step": 0.1,
                    "tooltip": "Target audio duration in seconds (0 = auto-estimate from text)",
                }),
                "language": (["auto", "en", "ja", "zh"], {
                    "default": "auto",
                    "tooltip": "Language of the target text (auto = detect automatically)",
                }),
            },
        }

    RETURN_TYPES = ("AUDIO",)
    RETURN_NAMES = ("audio",)
    FUNCTION = "generate"
    CATEGORY = "audio/tts"
    DESCRIPTION = (
        "Generate speech from text using T5Gemma-TTS. "
        "Supports multilingual TTS (EN/JA/ZH), voice cloning, and duration control."
    )

    def generate(
        self,
        model,
        target_text: str,
        top_k: int = 30,
        top_p: float = 0.9,
        temperature: float = 0.8,
        seed: int = 1,
        reference_audio=None,
        reference_text: str = "",
        target_duration: float = 0.0,
        language: str = "auto",
    ):
        # Handle reference audio — save AUDIO dict to temp WAV if provided
        ref_audio_path = None
        temp_wav = None

        if reference_audio is not None:
            waveform = reference_audio["waveform"]  # [B, C, T]
            sr = reference_audio["sample_rate"]

            # Take first sample from batch
            wav = waveform[0]  # [C, T]
            if wav.shape[0] > 1:
                wav = wav.mean(dim=0, keepdim=True)  # mono

            temp_wav = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
            tts_engine.save_audio(temp_wav.name, wav, sr)
            ref_audio_path = temp_wav.name

        # Handle language
        lang = None if language == "auto" else language

        # Handle duration
        dur = target_duration if target_duration > 0 else None

        # Handle reference text
        ref_text = reference_text.strip() if reference_text else None

        try:
            waveform, sample_rate = tts_engine.generate_speech(
                resources=model,
                target_text=target_text,
                reference_audio_path=ref_audio_path,
                reference_text=ref_text,
                target_duration=dur,
                top_k=top_k,
                top_p=top_p,
                temperature=temperature,
                seed=seed,
                lang=lang,
            )
        finally:
            # Clean up temp file
            if temp_wav is not None:
                try:
                    os.unlink(temp_wav.name)
                except OSError:
                    pass

        # Convert to ComfyUI AUDIO format: {"waveform": [B, C, T], "sample_rate": int}
        # waveform from engine is [1, T] (mono)
        if waveform.ndim == 2:
            audio_tensor = waveform.unsqueeze(0)  # [1, 1, T]
        elif waveform.ndim == 3:
            audio_tensor = waveform
        else:
            audio_tensor = waveform.unsqueeze(0).unsqueeze(0)

        audio_output = {
            "waveform": audio_tensor,
            "sample_rate": sample_rate,
        }

        return (audio_output,)



# ═══════════════════════════════════════════════════════════════════════════
# Exports
# ═══════════════════════════════════════════════════════════════════════════

NODE_CLASS_MAPPINGS = {
    "T5GemmaTTS_ModelLoader": T5GemmaTTS_ModelLoader,
    "T5GemmaTTS_Generate": T5GemmaTTS_Generate,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "T5GemmaTTS_ModelLoader": "T5Gemma-TTS Model Loader",
    "T5GemmaTTS_Generate": "T5Gemma-TTS Generate",
}

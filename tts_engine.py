"""
Core TTS inference engine wrapping T5Gemma-TTS (HuggingFace format).

Adapted from: https://github.com/Aratako/T5Gemma-TTS/blob/main/inference_commandline_hf.py
"""

import logging
import os
import random
import re
import tempfile
import time
from functools import lru_cache
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import torch
import torchaudio

logger = logging.getLogger("T5GemmaTTS")

# ---------------------------------------------------------------------------
# Lazy imports (installed via requirements.txt)
# ---------------------------------------------------------------------------

_transformers_available = False
try:
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
    _transformers_available = True
except ImportError:
    AutoModelForSeq2SeqLM = None
    AutoTokenizer = None

# ---------------------------------------------------------------------------
# PyTorch 2.9+ audio backend compatibility helpers
# ---------------------------------------------------------------------------

def _torch_ge_29() -> bool:
    """Return True if PyTorch version is >= 2.9."""
    try:
        v = torch.__version__.split("+")[0]
        major, minor = map(int, v.split(".")[:2])
        return (major, minor) >= (2, 9)
    except Exception:
        return False


def _load_audio(audio_path: str, offset: int = -1, num_frames: int = -1):
    """Load audio file with PyTorch 2.9+ compatibility."""
    if _torch_ge_29():
        import soundfile as sf
        info = sf.info(audio_path)
        sr = info.samplerate
        if offset != -1 and num_frames != -1:
            wav, _ = sf.read(audio_path, start=offset, stop=offset + num_frames, dtype="float32")
        else:
            wav, _ = sf.read(audio_path, dtype="float32")
        wav = torch.from_numpy(wav)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        elif wav.ndim == 2:
            wav = wav.T
        return wav, sr
    else:
        if offset != -1 and num_frames != -1:
            wav, sr = torchaudio.load(audio_path, frame_offset=offset, num_frames=num_frames)
        else:
            wav, sr = torchaudio.load(audio_path)
        return wav, sr


def get_audio_info(audio_path: str):
    """Get audio file info."""
    if _torch_ge_29():
        import soundfile as sf
        return sf.info(audio_path)
    else:
        return torchaudio.info(audio_path)


def get_sample_rate(info) -> int:
    """Extract sample rate from audio info object."""
    if hasattr(info, "samplerate"):
        return info.samplerate
    return info.sample_rate


def save_audio(path: str, waveform: torch.Tensor, sample_rate: int):
    """Save audio waveform to file."""
    if waveform.ndim == 1:
        waveform = waveform.unsqueeze(0)
    if _torch_ge_29():
        import soundfile as sf
        sf.write(path, waveform.numpy().T, sample_rate)
    else:
        torchaudio.save(path, waveform, sample_rate)


# ---------------------------------------------------------------------------
# AudioTokenizer (XCodec2)
# ---------------------------------------------------------------------------

class AudioTokenizer:
    """Audio tokenizer wrapper (XCodec2 only) – adapted from data/tokenizer.py."""

    def __init__(
        self,
        device=None,
        backend: str = "xcodec2",
        model_name: Optional[str] = None,
        sample_rate: Optional[int] = None,
    ):
        if backend != "xcodec2":
            raise ValueError(f"Only xcodec2 backend is supported (got {backend}).")

        if device is None:
            device = torch.device("cpu")
            if torch.cuda.is_available():
                device = torch.device("cuda")
            elif torch.backends.mps.is_available():
                device = torch.device("mps")
        self._device = device
        self.backend = backend
        self.model_name = model_name

        try:
            from huggingface_hub import hf_hub_download
            from safetensors import safe_open
            from xcodec2.configuration_bigcodec import BigCodecConfig
            from xcodec2.modeling_xcodec2 import XCodec2Model
        except ImportError:
            raise ImportError(
                "xcodec2 module not found. Install with:\n"
                "  pip install https://huggingface.co/NandemoGHS/"
                "Anime-XCodec2-44.1kHz-v2/resolve/main/xcodec2-0.1.7.tar.gz"
            )

        model_id = model_name or "NandemoGHS/Anime-XCodec2-44.1kHz-v2"
        ckpt_path = hf_hub_download(repo_id=model_id, filename="model.safetensors")
        ckpt = {}
        with safe_open(ckpt_path, framework="pt", device="cpu") as f:
            for k in f.keys():
                ckpt[k.replace(".beta", ".bias")] = f.get_tensor(k)

        codec_config = BigCodecConfig.from_pretrained(model_id)
        self.codec = XCodec2Model.from_pretrained(
            None, config=codec_config, state_dict=ckpt
        )
        self.codec.eval()
        self.codec.to(device)

        self.sample_rate = sample_rate or int(getattr(self.codec.config, "sample_rate", 44100))
        encode_sr = getattr(self.codec.config, "encoder_sample_rate", None)
        if encode_sr is None:
            fe = getattr(self.codec, "feature_extractor", None)
            encode_sr = getattr(fe, "sampling_rate", None) if fe is not None else None
        self.encode_sample_rate = int(encode_sr) if encode_sr is not None else 16000
        self.channels = 1

    @property
    def device(self):
        return self._device

    def encode(self, wav: torch.Tensor) -> torch.Tensor:
        wav = wav.to(self.device)
        if wav.ndim == 3:
            wav = wav.squeeze(1)
        if wav.ndim == 1:
            wav = wav.unsqueeze(0)
        codes = self.codec.encode_code(input_waveform=wav, sample_rate=self.encode_sample_rate)
        if codes.ndim == 2:
            # (batch, T) → (batch, T, 1) → permute → (batch, 1, T)
            codes = codes.unsqueeze(-1)
            codes = codes.permute(0, 2, 1).contiguous()
        # If ndim == 3, encode_code already returned (batch, n_codebooks, T)
        return codes.to(dtype=torch.long)

    def decode(self, frames: torch.Tensor) -> torch.Tensor:
        codes = frames
        if codes.ndim == 2:
            codes = codes.unsqueeze(1)
        codes = codes.long().to(self.device)
        recon = self.codec.decode_code(codes)
        return recon


def tokenize_audio(tokenizer: AudioTokenizer, audio_path: str, offset=-1, num_frames=-1):
    """Load and tokenize an audio file."""
    wav, sr = _load_audio(audio_path, offset, num_frames)
    target_sr = getattr(tokenizer, "encode_sample_rate", tokenizer.sample_rate)
    if sr != target_sr:
        wav = wav.to(dtype=torch.float32)
        wav = torchaudio.transforms.Resample(sr, target_sr)(wav)
    if wav.shape[0] == 2:
        wav = wav.mean(dim=0, keepdim=True)
    wav = wav.unsqueeze(0)
    with torch.no_grad():
        encoded_frames = tokenizer.encode(wav)
    return encoded_frames


# ---------------------------------------------------------------------------
# Language detection & duration estimation
# ---------------------------------------------------------------------------

try:
    from langdetect import DetectorFactory, LangDetectException, detect as _langdetect
    DetectorFactory.seed = 0
except ImportError:
    _langdetect = None
    LangDetectException = Exception

try:
    from g2p_en import G2p
except ImportError:
    G2p = None

try:
    import pyopenjtalk
except ImportError:
    pyopenjtalk = None

try:
    from pypinyin import Style, lazy_pinyin
except ImportError:
    Style = None
    lazy_pinyin = None


SPP_DEFAULT = {"en": 0.085, "ja": 0.10, "zh": 0.27, "other": 0.11}
SPP_MINMAX = {
    "en": (0.06, 0.12),
    "ja": (0.07, 0.15),
    "zh": (0.18, 0.36),
    "other": (0.07, 0.18),
}
MIN_DURATION_SEC = 0.5
MAX_DURATION_SEC = 120.0

_g2p_en_instance = None


def detect_language(text: str) -> str:
    """Return coarse language code: en / ja / zh / other."""
    text = text.strip()
    if not text:
        return "other"

    def _heuristic():
        has_hira_kata = re.search(r"[\u3040-\u30ff]", text)
        has_cjk = re.search(r"[\u4e00-\u9fff]", text)
        if has_hira_kata:
            return "ja"
        if has_cjk:
            return "zh"
        return None

    if _langdetect is not None:
        try:
            lang = _langdetect(text)
            if lang.startswith("ja"):
                return "ja"
            if lang.startswith("zh") or lang in {"yue"}:
                return "zh"
            if lang.startswith("en"):
                return "en"
        except Exception:
            pass

    guess = _heuristic()
    return guess if guess else "en"


def _phoneme_count(text: str, lang: str) -> int:
    global _g2p_en_instance
    if lang == "en":
        if G2p is None:
            return len(text)
        if _g2p_en_instance is None:
            _g2p_en_instance = G2p()
        phonemes = _g2p_en_instance(text)
        return len([p for p in phonemes if p and p not in {" ", "<pad>", "<s>", "</s>", "<unk>"}])
    if lang == "ja":
        if pyopenjtalk is None:
            return len(text)
        ph = pyopenjtalk.g2p(text)
        return len([p for p in ph.split(" ") if p and p not in {"pau", "sil"}])
    if lang == "zh":
        if lazy_pinyin is None or Style is None:
            return len(text)
        syllables = lazy_pinyin(text, style=Style.NORMAL, neutral_tone_with_five=True)
        return len([s for s in syllables if s and re.search(r"[a-zA-Z]", s)])
    return max(len(text), 1)


def _punctuation_bonus_sec(text: str) -> float:
    t = text.strip()
    major = len(re.findall(r"[.!?。！？]", t))
    minor = len(re.findall(r"[、，,;；:]", t))
    if t and t[-1] in ".!?。！？":
        major = max(0, major - 1)
    ellipsis = len(re.findall(r"(…|\.\.\.)", t))
    dash_pause = len(re.findall(r"(—|--)", t))
    return min(10.0, major * 0.40 + minor * 0.20 + ellipsis * 1.0 + dash_pause * 0.12)


def _clamp(val, bounds):
    lo, hi = bounds
    return max(lo, min(hi, val))


def _canonicalize_lang(lang):
    if not lang:
        return None
    lang = lang.lower()
    if lang.startswith("ja"):
        return "ja"
    if lang.startswith("zh") or lang in {"yue"}:
        return "zh"
    if lang.startswith("en"):
        return "en"
    return lang


def estimate_duration(
    target_text: str,
    reference_speech: Optional[str] = None,
    reference_transcript: Optional[str] = None,
    target_lang: Optional[str] = None,
    reference_lang: Optional[str] = None,
) -> float:
    """Estimate target duration (seconds) using phoneme-aware pacing."""
    target_text = target_text or ""
    ref_has_audio = reference_speech and os.path.isfile(reference_speech)

    tgt_lang = _canonicalize_lang(target_lang) or (detect_language(target_text) if target_text else "en")
    tgt_phonemes = max(_phoneme_count(target_text, tgt_lang), 1)
    spp = SPP_DEFAULT.get(tgt_lang, SPP_DEFAULT["other"])

    if ref_has_audio:
        try:
            info = get_audio_info(reference_speech)
            sr = get_sample_rate(info)
            if hasattr(info, "num_frames"):
                audio_duration = info.num_frames / sr
            elif hasattr(info, "frames"):
                audio_duration = info.frames / sr
            else:
                audio_duration = None
        except Exception:
            audio_duration = None

        if audio_duration and audio_duration > 0:
            ref_text = reference_transcript or target_text
            ref_lang = _canonicalize_lang(reference_lang) or detect_language(ref_text)
            ref_phonemes = max(_phoneme_count(ref_text, ref_lang), 1)
            spp = audio_duration / ref_phonemes
            spp = _clamp(spp, SPP_MINMAX.get(ref_lang, SPP_MINMAX["other"]))

    if ref_has_audio:
        punct_bonus = _punctuation_bonus_sec(target_text) * 0.3
    else:
        punct_bonus = _punctuation_bonus_sec(target_text)
    duration = tgt_phonemes * spp + punct_bonus
    duration = max(MIN_DURATION_SEC, min(duration, MAX_DURATION_SEC))
    return duration


# ---------------------------------------------------------------------------
# Text normalization
# ---------------------------------------------------------------------------

# Japanese text normalization (mirrors dataset-side normalization)
_REPLACE_MAP = {
    r"\t": "",
    r"\[n\]": "",
    r" ": "",
    r"\u3000": "",
    r"[;\u25bc\u2640\u2642\u300a\u300b\u226a\u226b\u2460\u2461\u2462\u2463\u2464\u2465]": "",
    r"[\u02d7\u2010-\u2015\u2043\u2212\u23af\u23e4\u2500\u2501\u2e3a\u2e3b]": "",
    r"[\uff5e\u301C]": "\u30fc",
    r"\uff1f": "?",
    r"\uff01": "!",
    r"[\u25cf\u25ef\u3007]": "\u25cb",
    r"\u2665": "\u2661",
}
_FULLWIDTH_ALPHA_TO_HALFWIDTH = str.maketrans(
    {
        chr(full): chr(half)
        for full, half in zip(
            list(range(0xFF21, 0xFF3B)) + list(range(0xFF41, 0xFF5B)),
            list(range(0x41, 0x5B)) + list(range(0x61, 0x7B)),
        )
    }
)
_HALFWIDTH_KATAKANA_CHARS = (
    "\uff66\uff67\uff68\uff69\uff6a\uff6b\uff6c\uff6d\uff6e\uff6f"
    "\uff70\uff71\uff72\uff73\uff74\uff75\uff76\uff77\uff78\uff79"
    "\uff7a\uff7b\uff7c\uff7d\uff7e\uff7f\uff80\uff81\uff82\uff83"
    "\uff84\uff85\uff86\uff87\uff88\uff89\uff8a\uff8b\uff8c\uff8d"
    "\uff8e\uff8f\uff90\uff91\uff92\uff93\uff94\uff95\uff96\uff97"
    "\uff98\uff99\uff9a\uff9b\uff9c\uff9d"
)
_FULLWIDTH_KATAKANA_CHARS = (
    "\u30f2\u30a1\u30a3\u30a5\u30a7\u30a9\u30e3\u30e5\u30e7\u30c3"
    "\u30fc\u30a2\u30a4\u30a6\u30a8\u30aa\u30ab\u30ad\u30af\u30b1"
    "\u30b3\u30b5\u30b7\u30b9\u30bb\u30bd\u30bf\u30c1\u30c4\u30c6"
    "\u30c8\u30ca\u30cb\u30cc\u30cd\u30ce\u30cf\u30d2\u30d5\u30d8"
    "\u30db\u30de\u30df\u30e0\u30e1\u30e2\u30e4\u30e6\u30e8\u30e9"
    "\u30ea\u30eb\u30ec\u30ed\u30ef\u30f3"
)
_HALFWIDTH_KATAKANA_TO_FULLWIDTH = str.maketrans(
    _HALFWIDTH_KATAKANA_CHARS, _FULLWIDTH_KATAKANA_CHARS
)
_FULLWIDTH_DIGITS_TO_HALFWIDTH = str.maketrans(
    {
        chr(full): chr(half)
        for full, half in zip(range(0xFF10, 0xFF1A), range(0x30, 0x3A))
    }
)


def _normalize_japanese_text(text: str) -> str:
    """Mirror dataset-side normalization; used only when lang=ja."""
    for pattern, replacement in _REPLACE_MAP.items():
        text = re.sub(pattern, replacement, text)
    text = text.translate(_FULLWIDTH_ALPHA_TO_HALFWIDTH)
    text = text.translate(_FULLWIDTH_DIGITS_TO_HALFWIDTH)
    text = text.translate(_HALFWIDTH_KATAKANA_TO_FULLWIDTH)
    text = re.sub(r"\u2026{3,}", "\u2026\u2026", text)
    return text


def normalize_text_with_lang(text: str, lang: Optional[str] = None):
    """Normalize text and detect/return language."""
    resolved_lang = lang.lower() if isinstance(lang, str) else None
    if not text:
        return text, resolved_lang
    if resolved_lang is None:
        resolved_lang = detect_language(text)
    if resolved_lang and resolved_lang.startswith("ja"):
        return _normalize_japanese_text(text), resolved_lang
    return text, resolved_lang


# ---------------------------------------------------------------------------
# Whisper transcription
# ---------------------------------------------------------------------------

@lru_cache(maxsize=2)
def _get_whisper_model(device: str = "cpu"):
    """Load and cache transformers Whisper model and processor."""
    from transformers import WhisperProcessor, WhisperForConditionalGeneration
    model_name = "openai/whisper-large-v3-turbo"
    logger.info(f"Loading Whisper model ({model_name}) on {device}...")
    processor = WhisperProcessor.from_pretrained(model_name)
    model = WhisperForConditionalGeneration.from_pretrained(model_name)
    model = model.to(device)
    model.eval()
    return model, processor


def transcribe_audio(audio_path: str, device: str = "cpu") -> str:
    """Transcribe audio file using transformers Whisper."""
    model, processor = _get_whisper_model(device)
    wav, sr = _load_audio(audio_path)
    if sr != 16000:
        wav = torchaudio.transforms.Resample(sr, 16000)(wav)
    if wav.shape[0] > 1:
        wav = wav.mean(dim=0, keepdim=True)
    input_features = processor(
        wav.squeeze().numpy(),
        sampling_rate=16000,
        return_tensors="pt",
    ).input_features.to(device)
    with torch.no_grad():
        predicted_ids = model.generate(input_features)
    return processor.batch_decode(predicted_ids, skip_special_tokens=True)[0]


# ---------------------------------------------------------------------------
# Inference helpers (adapted from inference_tts_utils.py)
# ---------------------------------------------------------------------------

def _make_pad_mask(lengths: torch.Tensor, max_len: int = 0) -> torch.Tensor:
    """Create a padding mask from sequence lengths."""
    max_len = max(max_len, lengths.max().item())
    indices = torch.arange(max_len, device=lengths.device)
    return indices.unsqueeze(0) >= lengths.unsqueeze(1)


@torch.no_grad()
def inference_one_sample(
    model,
    model_args,
    text_tokenizer,
    audio_tokenizer: AudioTokenizer,
    audio_fn: Optional[str],
    target_text: str,
    lang: Optional[str],
    device: str,
    decode_config: dict,
    prompt_end_frame: int,
    target_generation_length: float,
    prefix_transcript: Optional[str] = None,
    quiet: bool = False,
    repeat_prompt: int = 0,
    multi_trial: Optional[list] = None,
    return_frames: bool = False,
    num_samples: int = 1,
):
    """Run TTS inference for one text sample. Adapted from inference_tts_utils.py."""
    multi_trial = multi_trial or []

    n_codebooks = 1
    empty_token = int(getattr(model_args, "empty_token", 0))
    codec_sr = int(decode_config["codec_sr"])
    y_sep_token = getattr(model_args, "y_sep_token", None)
    x_sep_token = getattr(model_args, "x_sep_token", None)
    eos_token = getattr(model_args, "eos", getattr(model_args, "eog", None))
    add_eos_token = getattr(model_args, "add_eos_to_text", 0)
    add_bos_token = getattr(model_args, "add_bos_to_text", 0)

    silence_tokens = decode_config.get("silence_tokens", [])
    if isinstance(silence_tokens, str):
        silence_tokens = eval(silence_tokens)

    has_reference_audio = (
        audio_fn is not None and str(audio_fn).lower() not in {"", "none", "null"}
    )

    if has_reference_audio:
        encoded_frames = tokenize_audio(
            audio_tokenizer,
            audio_fn,
            offset=0,
            num_frames=prompt_end_frame if prompt_end_frame > 0 else -1,
        )
    else:
        encoded_frames = torch.empty(
            (1, n_codebooks, 0), dtype=torch.long, device=audio_tokenizer.device
        )

    if encoded_frames.ndim == 2:
        encoded_frames = encoded_frames.unsqueeze(0)

    single_encoded_frames = encoded_frames.clone()

    if isinstance(repeat_prompt, int) and repeat_prompt > 0:
        cur = repeat_prompt
        while cur > 0:
            encoded_frames = torch.cat([encoded_frames, single_encoded_frames], dim=2)
            cur -= 1

    if y_sep_token is not None and has_reference_audio and encoded_frames.shape[2] > 0:
        encoded_frames = torch.cat(
            [
                encoded_frames,
                torch.full((1, n_codebooks, 1), y_sep_token, dtype=torch.long, device=encoded_frames.device),
            ],
            dim=2,
        )

    original_audio = encoded_frames.transpose(2, 1).contiguous()  # [B, T, K]
    prompt_frames = original_audio.shape[1]

    # Text processing
    target_text, lang = normalize_text_with_lang(target_text, lang)
    if prefix_transcript:
        prefix_transcript, _ = normalize_text_with_lang(prefix_transcript, lang)

    def encode_text_hf(text):
        if isinstance(text, list):
            text = " ".join(text)
        return text_tokenizer.encode(text.strip(), add_special_tokens=False)

    text_tokens = encode_text_hf(target_text)
    if prefix_transcript:
        prefix_tokens = encode_text_hf(prefix_transcript)
        if x_sep_token is not None:
            text_tokens = prefix_tokens + [x_sep_token] + text_tokens
        else:
            text_tokens = prefix_tokens + text_tokens

    if add_eos_token:
        text_tokens.append(add_eos_token)
    if add_bos_token:
        text_tokens = [add_bos_token] + text_tokens

    text_tokens = torch.LongTensor(text_tokens).unsqueeze(0)
    text_tokens_lens = torch.LongTensor([text_tokens.shape[-1]])

    # tgt_y_lens must be the TOTAL target length (prompt + generation),
    # because the model's force-stop uses: time_budget = tgt_y_lens - (prompt_frames+1) + extra
    gen_frames_target = int(target_generation_length * codec_sr)
    tgt_y_lens = torch.LongTensor([prompt_frames + gen_frames_target])

    if not quiet:
        logger.info(
            f"text_tokens.shape={text_tokens.shape}, "
            f"prompt_frames={prompt_frames}, "
            f"tgt_generation_len={target_generation_length:.2f}s "
            f"({gen_frames_target} gen frames), "
            f"tgt_y_lens={tgt_y_lens[0].item()} (prompt+gen)"
        )

    stime = time.time()
    assert multi_trial == []
    if not quiet:
        logger.info(f"running inference with num_samples={num_samples}")

    concat_frames, gen_frames = model.inference_tts(
        text_tokens.to(device),
        text_tokens_lens.to(device),
        original_audio.to(device),
        tgt_y_lens=tgt_y_lens.to(device),
        top_k=decode_config["top_k"],
        top_p=decode_config["top_p"],
        min_p=decode_config.get("min_p", 0),
        temperature=decode_config["temperature"],
        stop_repetition=decode_config.get("stop_repetition", 3),
        silence_tokens=silence_tokens,
        prompt_frames=prompt_frames,
        num_samples=num_samples,
    )

    inference_time = time.time() - stime
    if not quiet:
        logger.info(f"inference took: {inference_time:.4f} sec.")
        logger.info(f"concat_frames shape: {concat_frames.shape}, gen_frames shape: {gen_frames.shape}")
        logger.info(f"y_sep_token={y_sep_token}, eos_token={eos_token}")

    # Strip sep/eos tokens per sample, returning list of variable-length tensors.
    def _strip(frames, sep_tok, eos_tok):
        results = []
        for b in range(frames.shape[0]):
            sample = frames[b:b+1]  # [1, K, T]
            mask = torch.ones_like(sample, dtype=torch.bool)
            if sep_tok is not None:
                mask &= sample.ne(sep_tok)
            if eos_tok is not None:
                mask &= sample.ne(eos_tok)
            if mask.all():
                results.append(sample)
            else:
                valid_len = int(mask[0, 0].sum().item())
                cleaned = sample[0, 0][mask[0, 0]][:valid_len]
                results.append(cleaned.view(1, 1, -1))
        return results

    gen_frames_list = _strip(gen_frames, y_sep_token, eos_token)
    
    if not quiet:
        for i, gf in enumerate(gen_frames_list):
            logger.info(f"gen_frames_list[{i}] shape after stripping: {gf.shape}")

    # Decode audio
    gen_samples = []
    for i in range(num_samples):
        frames_to_decode = gen_frames_list[i]
        if frames_to_decode.shape[-1] == 0:
            logger.warning(f"Sample {i}: empty frames after stripping, using raw gen_frames")
            frames_to_decode = gen_frames[i:i+1]
        gen_sample = audio_tokenizer.decode(frames_to_decode)
        gen_samples.append(gen_sample)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if num_samples == 1:
        return None, gen_samples[0]
    return None, gen_samples


# ---------------------------------------------------------------------------
# High-level API for ComfyUI
# ---------------------------------------------------------------------------

def seed_everything(seed: int = 1):
    """Seed all RNGs for reproducibility."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def _device_str_from_map(device_map, fallback: str) -> str:
    if not device_map:
        return fallback
    for dev in device_map.values():
        if dev in ("cpu", "disk"):
            continue
        if isinstance(dev, int):
            return f"cuda:{dev}"
        if isinstance(dev, torch.device):
            return str(dev)
        if isinstance(dev, str):
            return dev
    return fallback


def load_model(
    model_dir: str = "Aratako/T5Gemma-TTS-2b-2b",
    device_preference: str = "auto",
    xcodec2_model_name: Optional[str] = None,
    use_torch_compile: bool = False,
    cpu_codec: bool = False,
    cpu_whisper: bool = False,
) -> Dict[str, Any]:
    """
    Load T5Gemma-TTS model and tokenizers.
    Returns a dict with all resources needed for inference.
    """
    if not _transformers_available:
        raise ImportError(
            "transformers is not installed. Install with: pip install transformers"
        )

    # Determine device
    if device_preference == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
        else:
            device = "cpu"
    else:
        device = device_preference

    logger.info(f"Loading T5Gemma-TTS model from {model_dir} on {device}...")

    # Suppress INFO-level logging from transformers config to avoid
    # JSON serialization error when dtype=torch.bfloat16 is in config dict
    import logging as _logging
    _config_logger = _logging.getLogger("transformers.configuration_utils")
    _prev_level = _config_logger.level
    _config_logger.setLevel(_logging.WARNING)

    try:
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_dir,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map="auto",
        )
    finally:
        _config_logger.setLevel(_prev_level)

    is_quantized = getattr(model, "is_loaded_in_8bit", False) or getattr(
        model, "is_loaded_in_4bit", False
    )
    has_device_map = bool(getattr(model, "hf_device_map", None))
    if not is_quantized and device != "cpu" and not has_device_map:
        model = model.to(device)
    if has_device_map:
        device = _device_str_from_map(model.hf_device_map, device)
    model.eval()
    cfg = model.config

    tokenizer_name = getattr(cfg, "text_tokenizer_name", None) or getattr(
        cfg, "t5gemma_model_name", None
    )
    text_tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    # Audio tokenizer
    xcodec2_name = xcodec2_model_name or getattr(cfg, "xcodec2_model_name", None)
    codec_device = torch.device("cpu") if cpu_codec else torch.device(device)
    audio_tokenizer = AudioTokenizer(
        device=codec_device,
        backend="xcodec2",
        model_name=xcodec2_name,
    )

    # torch.compile
    if use_torch_compile and torch.cuda.is_available() and not cpu_codec:
        try:
            model = torch.compile(model, mode="reduce-overhead")
            audio_tokenizer.codec = torch.compile(audio_tokenizer.codec, mode="reduce-overhead")
            logger.info("torch.compile applied successfully.")
        except Exception as e:
            logger.warning(f"torch.compile failed: {e}")

    codec_audio_sr = getattr(cfg, "codec_audio_sr", audio_tokenizer.sample_rate)
    codec_sr = getattr(cfg, "encodec_sr", 50)
    # Align the actual sample rate with the tokenizer (e.g., 44.1 kHz)
    codec_audio_sr = audio_tokenizer.sample_rate

    whisper_device = "cpu" if cpu_whisper else device

    return {
        "model": model,
        "cfg": cfg,
        "text_tokenizer": text_tokenizer,
        "audio_tokenizer": audio_tokenizer,
        "device": device,
        "codec_audio_sr": codec_audio_sr,
        "codec_sr": codec_sr,
        "whisper_device": whisper_device,
    }


def generate_speech(
    resources: Dict[str, Any],
    target_text: str,
    reference_audio_path: Optional[str] = None,
    reference_text: Optional[str] = None,
    target_duration: Optional[float] = None,
    top_k: int = 30,
    top_p: float = 0.9,
    temperature: float = 0.8,
    seed: int = 1,
    lang: Optional[str] = None,
) -> Tuple[torch.Tensor, int]:
    """
    Generate speech audio. Returns (waveform_tensor, sample_rate).
    
    waveform_tensor shape: [1, T] (mono)
    """
    seed_everything(seed)

    model = resources["model"]
    cfg = resources["cfg"]
    text_tokenizer = resources["text_tokenizer"]
    audio_tokenizer = resources["audio_tokenizer"]
    device = resources["device"]
    codec_audio_sr = resources["codec_audio_sr"]
    codec_sr = resources["codec_sr"]
    whisper_device = resources["whisper_device"]

    silence_tokens = []
    stop_repetition = 3

    no_reference_audio = (
        reference_audio_path is None
        or str(reference_audio_path).strip().lower() in {"", "none", "null"}
        or not os.path.isfile(reference_audio_path)
    )
    has_reference_text = reference_text not in (None, "", "none", "null") and reference_text.strip() != ""

    if no_reference_audio and has_reference_text:
        logger.warning("reference_text provided without reference audio – ignoring reference_text.")
        has_reference_text = False

    if no_reference_audio:
        prefix_transcript = ""
    elif not has_reference_text:
        prefix_transcript = transcribe_audio(reference_audio_path, whisper_device)
        logger.info(f"Whisper transcribed: {prefix_transcript}")
    else:
        prefix_transcript = reference_text

    # Language + normalization
    lang = None if lang in {None, "", "none", "null"} else str(lang)
    target_text, lang_code = normalize_text_with_lang(target_text, lang)
    if prefix_transcript:
        prefix_transcript, _ = normalize_text_with_lang(prefix_transcript, lang_code)

    # Duration estimation
    if target_duration is None or target_duration <= 0:
        target_generation_length = estimate_duration(
            target_text=target_text,
            reference_speech=None if no_reference_audio else reference_audio_path,
            reference_transcript=None if no_reference_audio else prefix_transcript,
            target_lang=lang_code,
            reference_lang=lang_code,
        )
        logger.info(f"Auto-estimated duration: {target_generation_length:.2f}s")
    else:
        target_generation_length = float(target_duration)

    # Prompt end frame
    if not no_reference_audio:
        info = get_audio_info(reference_audio_path)
        prompt_end_frame = int(100 * get_sample_rate(info))  # cut_off_sec=100
    else:
        prompt_end_frame = 0

    decode_config = {
        "top_k": top_k,
        "top_p": top_p,
        "min_p": 0,
        "temperature": temperature,
        "stop_repetition": stop_repetition,
        "codec_audio_sr": codec_audio_sr,
        "codec_sr": codec_sr,
        "silence_tokens": silence_tokens,
        "sample_batch_size": 1,
    }

    _, gen_audio = inference_one_sample(
        model=model,
        model_args=cfg,
        text_tokenizer=text_tokenizer,
        audio_tokenizer=audio_tokenizer,
        audio_fn=None if no_reference_audio else reference_audio_path,
        target_text=target_text,
        lang=lang_code,
        device=device,
        decode_config=decode_config,
        prompt_end_frame=prompt_end_frame,
        target_generation_length=target_generation_length,
        prefix_transcript=prefix_transcript,
        multi_trial=[],
        repeat_prompt=0,
        return_frames=False,
        num_samples=1,
    )

    # gen_audio shape: could be [1, 1, T] or [1, T]
    audio = gen_audio[0].detach().cpu()
    if audio.ndim == 2 and audio.shape[0] == 1:
        audio = audio.squeeze(0)
    if audio.ndim == 1:
        audio = audio.unsqueeze(0)  # [1, T] mono

    return audio, codec_audio_sr

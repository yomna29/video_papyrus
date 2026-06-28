"""
tts_engine.py
-------------
Habibi-TTS EGY wrapper for per-slide audio generation.

Responsibilities:
    - Load the Habibi EGY Specialized checkpoint (or a further-finetuned one)
    - Accept a narration string (Egyptian Arabic + English code-switching)
    - Generate a WAV file per slide
    - Return (audio_path, duration_seconds) per slide
    - Handle long narrations via sentence-level chunking + concatenation
      (F5-TTS degrades on very long inputs)

Code-switching strategy:
    Egyptian Arabic text is passed as-is; English technical words left in
    Latin script within the Arabic string. F5-TTS handles this natively
    because the Habibi checkpoint is bilingual (Arabic + English).

    Example input:
        "النهارده حنتكلم عن الـ gradient descent وإزاي بيشتغل"

Diacritization:
    NOT required. Habibi was trained to work without diacritics.
    If you later need phoneme-level control, set `use_phonemes=True`
    and provide an epitran-based G2P function via `phoneme_fn`.
"""

from __future__ import annotations

from contextlib import contextmanager, suppress
from types import SimpleNamespace
import importlib.util
import json
import re
import sys
import tempfile
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Optional

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class TTSConfig:
    # "ali_chatterbox_dahih_lora" delegates to
    # ../audio_gen/generate_narration_namaa_dahih_lora.py and applies the
    # Dahih LoRA adapter on top of the AliAbdallah Chatterbox checkpoint.
    # "namaa_dahih_lora" is kept as a backwards-compatible alias.
    # "namaa" keeps the older AliAbdallah-only path, and "habibi" keeps the
    # original F5/Habibi path.
    backend: str = "ali_chatterbox_dahih_lora"

    # ── Model ──────────────────────────────────────────────────────────────
    # Use your further-finetuned checkpoint path here once ready.
    # Falls back to the official Habibi EGY Specialized HF repo.
    model_repo: str = "SWivid/Habibi-TTS"
    dialect: str = "EGY"                        # Habibi dialect ID
    checkpoint_path: Optional[str] = None       # local .pt path overrides repo

    # ── Reference audio for voice cloning ──────────────────────────────────
    # Provide a 6-15s clean Egyptian Arabic reference clip.
    # If None, Habibi uses its default internal speaker.
    ref_audio_path: Optional[str] = None
    ref_audio_text: Optional[str] = None        # transcript of the ref clip

    # ── Output ─────────────────────────────────────────────────────────────
    output_dir: str = "audio"
    sample_rate: int = 24000

    # ── Chunking ───────────────────────────────────────────────────────────
    # The Chatterbox LoRA path is unstable on very tiny chunks, but can drift
    # on very long chunks. Keep chunks moderate and merge short fragments.
    # Narrations longer than max_chunk_chars are split at sentence boundaries.
    max_chunk_chars: int = 320
    min_chunk_chars: int = 100

    # ── Speed ──────────────────────────────────────────────────────────────
    speed: float = 1.0                          # 0.7 – 1.3 reasonable range

    # ── Phoneme mode (optional, advanced) ──────────────────────────────────
    use_phonemes: bool = False
    # phoneme_fn: callable(str) -> str mapping text → IPA/phoneme string
    # Supply your own epitran wrapper here if needed.
    phoneme_fn: Optional[Callable[[str], str]] = field(default=None, repr=False)

    # ── Device ─────────────────────────────────────────────────────────────
    device: str = ""                            # empty = auto

    # AliAbdallah Chatterbox / audio_gen backend
    audio_gen_dir: Optional[str] = None
    model_cache_dir: Optional[str] = None
    namaa_finetuned: bool = True
    namaa_checkpoint_path: str = ""
    namaa_checkpoint_repo: str = ""
    namaa_checkpoint_file: str = "model.safetensors"
    namaa_checkpoint_revision: str = "main"
    namaa_lora_adapter_repo: str = "YomnaGharib/namaa-dahih-egyptian-lora"
    namaa_lora_adapter_subfolder: str = "latest"
    namaa_lora_adapter_revision: str = "main"
    namaa_lora_no_adapter: bool = False
    namaa_lora_hf_token: str = ""
    namaa_lora_load_foundation_first: bool = False
    namaa_lora_foundation_repo: str = "NAMAA-Space/NAMAA-Egyptian-TTS"
    namaa_lora_foundation_t3_file: str = "t3_mtl23ls_v2.safetensors"
    namaa_lora_foundation_revision: str = "main"
    punctuation_mode: str = "pause"
    pause_ms: int = 200
    transition_ms: int = 400
    comma_pause_ms: int = 120
    stop_pause_ms: int = 240
    keep_parentheses: bool = False
    keep_diacritics: bool = False
    keep_quotes: bool = False
    retries: int = 4
    split_retry_passes: int = 1
    min_split_chars: int = 55
    retry_sleep_sec: float = 0.2
    generation_preset: str = "conservative"
    max_duration_guard: bool = True
    max_duration_min_sec: float = 4.0
    max_duration_padding_sec: float = 1.5
    max_duration_chars_per_sec: float = 7.5
    fade_ms: int = 8
    peak_normalize: bool = True
    peak_target: float = 0.95


DEFAULT_TTS_CONFIG = TTSConfig()

ALI_CHATTERBOX_LORA_BACKENDS = {"ali_chatterbox_dahih_lora", "namaa_dahih_lora"}

CONSERVATIVE_CHATTERBOX_VARIANTS = [
    dict(exaggeration=0.06, cfg_weight=0.06, temperature=0.015, repetition_penalty=14.0, min_p=0.45, top_p=0.25),
    dict(exaggeration=0.05, cfg_weight=0.05, temperature=0.010, repetition_penalty=16.0, min_p=0.50, top_p=0.22),
    dict(exaggeration=0.04, cfg_weight=0.04, temperature=0.005, repetition_penalty=18.0, min_p=0.55, top_p=0.18),
    dict(exaggeration=0.03, cfg_weight=0.03, temperature=0.002, repetition_penalty=20.0, min_p=0.60, top_p=0.15),
]

EXAGGERATED_CHATTERBOX_VARIANTS = [
    dict(exaggeration=0.35, cfg_weight=0.35, temperature=0.12, repetition_penalty=6.0, min_p=0.20, top_p=0.60),
    dict(exaggeration=0.30, cfg_weight=0.30, temperature=0.10, repetition_penalty=7.0, min_p=0.22, top_p=0.55),
    dict(exaggeration=0.25, cfg_weight=0.25, temperature=0.08, repetition_penalty=8.0, min_p=0.25, top_p=0.50),
    dict(exaggeration=0.20, cfg_weight=0.20, temperature=0.06, repetition_penalty=9.0, min_p=0.30, top_p=0.45),
]

# ---------------------------------------------------------------------------
# Result dataclass
# ---------------------------------------------------------------------------

@dataclass
class TTSResult:
    audio_path: Path
    duration: float      # seconds
    slide_index: int
    text: str


# ---------------------------------------------------------------------------
# Text pre-processing
# ---------------------------------------------------------------------------

# Sentence boundary pattern: split on Arabic/Latin punctuation
_SENT_SPLIT = re.compile(r'(?<=[.!?؟،,\n])\s+')


def _split_into_chunks(text: str, max_chars: int) -> list[str]:
    """
    Split narration into chunks ≤ max_chars at sentence boundaries.
    Falls back to splitting at commas, then hard-cuts if no boundary found.
    """
    if len(text) <= max_chars:
        return [text.strip()]

    sentences = _SENT_SPLIT.split(text)
    chunks: list[str] = []
    current = ""

    for sent in sentences:
        sent = sent.strip()
        if not sent:
            continue
        if len(current) + len(sent) + 1 <= max_chars:
            current = (current + " " + sent).strip()
        else:
            if current:
                chunks.append(current)
            # If a single sentence is still too long, hard-cut at max_chars
            while len(sent) > max_chars:
                chunks.append(sent[:max_chars])
                sent = sent[max_chars:].strip()
            current = sent

    if current:
        chunks.append(current)

    return chunks


def _preprocess_text(text: str, cfg: TTSConfig) -> str:
    """
    Normalise text before sending to TTS.
    - Strip excessive whitespace
    - Optionally convert to phonemes
    """
    text = re.sub(r'\s+', ' ', text).strip()

    if cfg.use_phonemes and cfg.phoneme_fn is not None:
        text = cfg.phoneme_fn(text)

    return text


@contextmanager
def _torchcodec_load_fallback():
    """
    Patch torchaudio.load to fall back to soundfile when TorchCodec fails.

    Recent torchaudio builds route load() through TorchCodec, which can break on
    Windows when FFmpeg/TorchCodec DLLs are missing or mismatched. Habibi/F5 only
    needs the reference clip loaded into a tensor, so a soundfile fallback is
    sufficient here.
    """
    try:
        import numpy as np
        import soundfile as sf
        import torch
        import torchaudio
    except ImportError:
        yield
        return

    original_load = torchaudio.load

    def safe_load(uri, *args, **kwargs):
        try:
            return original_load(uri, *args, **kwargs)
        except RuntimeError as exc:
            message = str(exc)
            if "torchcodec" not in message.lower() and "libtorchcodec" not in message.lower():
                raise

            if uri is None:
                raise ValueError(
                    "ref_audio_path is required for Habibi TTS. "
                    "Set TTSConfig(ref_audio_path='path/to/reference.wav', ref_audio_text='...')"
                ) from exc

            if args or kwargs:
                raise

            audio, sr = sf.read(str(uri), dtype="float32", always_2d=True)
            audio = np.ascontiguousarray(audio.T)
            return torch.from_numpy(audio), sr

    torchaudio.load = safe_load
    try:
        yield
    finally:
        torchaudio.load = original_load


def _resolve_device(device: str) -> str:
    if device:
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _audio_gen_dir(cfg: TTSConfig) -> Path:
    if cfg.audio_gen_dir:
        return Path(cfg.audio_gen_dir).expanduser().resolve()
    local_backend = Path(__file__).resolve().parent / "audio_backend"
    if local_backend.exists():
        return local_backend
    return _project_root() / "audio_gen"


def _load_audio_gen_module(
    cfg: TTSConfig,
    script_name: str = "generate_narration.py",
    module_name: str = "papyrus_audio_gen_generate_narration",
):
    audio_dir = _audio_gen_dir(cfg)
    script_path = audio_dir / script_name
    if not script_path.exists():
        raise FileNotFoundError(f"audio_gen script not found: {script_path}")

    if module_name in sys.modules:
        return sys.modules[module_name]

    sys.path.insert(0, str(audio_dir))
    spec = importlib.util.spec_from_file_location(module_name, script_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot import audio_gen script: {script_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _load_audio_gen_chatterbox_lora_module(cfg: TTSConfig):
    return _load_audio_gen_module(
        cfg,
        script_name="generate_narration_namaa_dahih_lora.py",
        module_name="papyrus_audio_gen_generate_narration_namaa_dahih_lora",
    )


def _namaa_args(cfg: TTSConfig) -> SimpleNamespace:
    audio_dir = _audio_gen_dir(cfg)
    reference = Path(cfg.ref_audio_path).expanduser().resolve() if cfg.ref_audio_path else audio_dir / "reference.wav"
    model_cache = Path(cfg.model_cache_dir).expanduser().resolve() if cfg.model_cache_dir else audio_dir / "models_cache"
    checkpoint_repo = cfg.namaa_checkpoint_repo or "AliAbdallah/egyptian-arabic-tts-chatterbox"
    return SimpleNamespace(
        input="",
        field="transcript_text",
        engine="namaa",
        output_dir=str(Path(cfg.output_dir).expanduser().resolve()),
        run_name="",
        reference=reference,
        model_cache=str(model_cache),
        device=cfg.device,
        namaa_finetuned=cfg.namaa_finetuned,
        namaa_checkpoint_path=cfg.namaa_checkpoint_path,
        namaa_checkpoint_repo=cfg.namaa_checkpoint_repo,
        namaa_checkpoint_file=cfg.namaa_checkpoint_file,
        namaa_checkpoint_revision=cfg.namaa_checkpoint_revision,
        start_checkpoint_path=cfg.namaa_checkpoint_path,
        start_checkpoint_repo=checkpoint_repo,
        start_checkpoint_file=cfg.namaa_checkpoint_file,
        start_checkpoint_revision=cfg.namaa_checkpoint_revision,
        adapter_repo=cfg.namaa_lora_adapter_repo,
        adapter_subfolder=cfg.namaa_lora_adapter_subfolder,
        adapter_revision=cfg.namaa_lora_adapter_revision,
        no_adapter=cfg.namaa_lora_no_adapter,
        hf_token=cfg.namaa_lora_hf_token,
        load_foundation_first=cfg.namaa_lora_load_foundation_first,
        foundation_repo=cfg.namaa_lora_foundation_repo,
        foundation_t3_file=cfg.namaa_lora_foundation_t3_file,
        foundation_revision=cfg.namaa_lora_foundation_revision,
        punctuation_mode=cfg.punctuation_mode,
        pause_ms=cfg.pause_ms,
        transition_ms=cfg.transition_ms,
        comma_pause_ms=cfg.comma_pause_ms,
        stop_pause_ms=cfg.stop_pause_ms,
        max_chars=cfg.max_chunk_chars,
        min_chars=cfg.min_chunk_chars,
        keep_parentheses=cfg.keep_parentheses,
        keep_diacritics=cfg.keep_diacritics,
        keep_quotes=cfg.keep_quotes,
        retries=cfg.retries,
        split_retry_passes=cfg.split_retry_passes,
        min_split_chars=cfg.min_split_chars,
        retry_sleep_sec=cfg.retry_sleep_sec,
        fade_ms=cfg.fade_ms,
        peak_normalize=cfg.peak_normalize,
        peak_target=cfg.peak_target,
        clean_only=False,
    )


def _expected_max_duration(text: str, cfg: TTSConfig) -> float:
    speech_chars = len(re.sub(r"\s+", "", text))
    return max(
        cfg.max_duration_min_sec,
        speech_chars / max(cfg.max_duration_chars_per_sec, 0.1) + cfg.max_duration_padding_sec,
    )


def _apply_duration_guard(engine, cfg: TTSConfig) -> None:
    if not cfg.max_duration_guard or getattr(engine, "_video_generation_duration_guard", False):
        return

    original_synthesize = engine.synthesize

    def guarded_synthesize(text, out_path, retry_index):
        duration = original_synthesize(text, out_path, retry_index)
        max_duration = _expected_max_duration(text, cfg)
        if duration > max_duration:
            with suppress(Exception):
                Path(out_path).unlink()
            raise RuntimeError(
                f"Generated audio too long: {duration:.2f}s for {len(text)} chars "
                f"(limit {max_duration:.2f}s)"
            )
        return duration

    engine.synthesize = guarded_synthesize
    engine._video_generation_duration_guard = True


def _prepare_chatterbox_events(module, text: str, args) -> list:
    transcript = text.replace("\r\n", "\n").replace("\r", "\n")
    transcript = module.clean_text_for_tts(
        transcript,
        keep_parentheses=args.keep_parentheses,
        remove_diacritics=not args.keep_diacritics,
        remove_quotes=not args.keep_quotes,
    )
    if args.punctuation_mode == "pause":
        transcript = module.punctuation_to_markers(transcript, args.comma_pause_ms, args.stop_pause_ms)
    elif args.punctuation_mode == "remove":
        transcript = re.sub(r"[,;:.?!]", " ", transcript)

    events = module.split_markers(transcript, args.pause_ms, args.transition_ms)
    prepared = []
    idx = 0
    for event in events:
        if event.kind == "silence":
            prepared.append(module.Event(index=idx, kind="silence", duration_ms=event.duration_ms, source=event.source))
            idx += 1
            continue
        for chunk in module.split_text_chunk(event.text, args.max_chars):
            prepared.append(module.Event(index=idx, kind="speech", text=chunk, source=event.source))
            idx += 1
    merge_short = getattr(module, "merge_short_speech_events", None)
    if callable(merge_short):
        prepared = merge_short(prepared, args.min_chars, args.max_chars)
    return prepared


def _engine_variants(engine) -> list[dict]:
    variants = []
    variants_fn = getattr(engine, "variants", None)
    if not callable(variants_fn):
        return variants
    for retry_index in range(4):
        try:
            variants.append(variants_fn(retry_index))
        except Exception:
            break
    return variants


def _apply_generation_preset(engine, cfg: TTSConfig) -> None:
    if cfg.generation_preset == "default":
        return
    if cfg.generation_preset not in {"conservative", "exaggerated"}:
        raise ValueError("generation_preset must be 'default', 'conservative', or 'exaggerated'.")

    def conservative_variants(retry_index: int) -> dict:
        return CONSERVATIVE_CHATTERBOX_VARIANTS[retry_index % len(CONSERVATIVE_CHATTERBOX_VARIANTS)]

    def exaggerated_variants(retry_index: int) -> dict:
        return EXAGGERATED_CHATTERBOX_VARIANTS[retry_index % len(EXAGGERATED_CHATTERBOX_VARIANTS)]

    engine.variants = conservative_variants if cfg.generation_preset == "conservative" else exaggerated_variants


def _write_chatterbox_manifest(
    manifest_path: Path,
    *,
    cfg: TTSConfig,
    module,
    base_module,
    engine,
    args,
    slide_index: int,
    audio_path: Path,
    narration: str,
    events: list,
    chunk_results: list,
    skipped: bool,
) -> None:
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "backend": cfg.backend,
        "generation_preset": cfg.generation_preset,
        "skipped_existing_audio": skipped,
        "slide_index": slide_index,
        "audio_path": str(audio_path.resolve()),
        "narration_chars": len(narration),
        "engine_class": f"{engine.__class__.__module__}.{engine.__class__.__name__}",
        "lora_script": str(Path(getattr(module, "__file__", "")).resolve()),
        "base_script": str(Path(getattr(base_module, "__file__", "")).resolve()),
        "reference": str(Path(args.reference).resolve()),
        "model_cache": str(Path(args.model_cache).resolve()),
        "device": getattr(engine, "device", args.device),
        "sample_rate": getattr(engine, "sample_rate", None),
        "adapter_repo": getattr(args, "adapter_repo", ""),
        "adapter_subfolder": getattr(args, "adapter_subfolder", ""),
        "adapter_revision": getattr(args, "adapter_revision", ""),
        "no_adapter": getattr(args, "no_adapter", False),
        "start_checkpoint_repo": getattr(args, "start_checkpoint_repo", ""),
        "start_checkpoint_file": getattr(args, "start_checkpoint_file", ""),
        "start_checkpoint_revision": getattr(args, "start_checkpoint_revision", ""),
        "start_checkpoint_path": getattr(args, "start_checkpoint_path", ""),
        "load_foundation_first": getattr(args, "load_foundation_first", False),
        "max_chars": args.max_chars,
        "min_chars": args.min_chars,
        "retries": args.retries,
        "split_retry_passes": args.split_retry_passes,
        "min_split_chars": args.min_split_chars,
        "max_duration_guard": cfg.max_duration_guard,
        "max_duration_min_sec": cfg.max_duration_min_sec,
        "max_duration_padding_sec": cfg.max_duration_padding_sec,
        "max_duration_chars_per_sec": cfg.max_duration_chars_per_sec,
        "punctuation_mode": args.punctuation_mode,
        "comma_pause_ms": args.comma_pause_ms,
        "stop_pause_ms": args.stop_pause_ms,
        "pause_ms": args.pause_ms,
        "transition_ms": args.transition_ms,
        "generation_variants_by_retry": _engine_variants(engine),
        "events": [
            {
                "index": event.index,
                "kind": event.kind,
                "text": getattr(event, "text", ""),
                "duration_ms": getattr(event, "duration_ms", 0),
            }
            for event in events
        ],
        "chunks": [
            {
                "event_index": row.event_index,
                "chunk_index": row.chunk_index,
                "kind": row.kind,
                "cleaned_text": row.cleaned_text,
                "audio_path": row.audio_path,
                "duration_sec": row.duration_sec,
                "status": row.status,
                "attempts": row.attempts,
                "error": row.error,
            }
            for row in chunk_results
        ],
    }
    manifest_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


_CHATTERBOX_ENGINE_CACHE: dict = {}


def _load_chatterbox_engine(module, cfg: TTSConfig, *, use_dahih_lora: bool = False):
    args = _namaa_args(cfg)
    cache_key = (
        cfg.backend,
        cfg.generation_preset,
        cfg.max_chunk_chars,
        cfg.min_chunk_chars,
        cfg.max_duration_guard,
        cfg.max_duration_min_sec,
        cfg.max_duration_padding_sec,
        cfg.max_duration_chars_per_sec,
        str(args.reference),
        str(args.model_cache),
        args.device,
        args.namaa_finetuned,
        args.namaa_checkpoint_path,
        args.namaa_checkpoint_repo,
        args.namaa_checkpoint_file,
        args.namaa_checkpoint_revision,
        args.adapter_repo,
        args.adapter_subfolder,
        args.adapter_revision,
        args.no_adapter,
        args.load_foundation_first,
        args.foundation_repo,
        args.foundation_t3_file,
        args.foundation_revision,
    )
    if cache_key not in _CHATTERBOX_ENGINE_CACHE:
        if not args.reference.exists():
            raise FileNotFoundError(f"Chatterbox reference WAV not found: {args.reference}")
        if use_dahih_lora:
            print(
                "[tts_engine] Loading AliAbdallah Chatterbox + Dahih LoRA backend "
                f"({args.adapter_repo}/{args.adapter_subfolder}, preset={cfg.generation_preset}) "
                f"from {Path(module.__file__).resolve()}"
            )
            engine = module.NamaaDahihLoraEngine(args)
        else:
            print(f"[tts_engine] Loading AliAbdallah Chatterbox backend via audio_gen (preset={cfg.generation_preset})")
            engine = module.NamaaEngine(args)
        _apply_generation_preset(engine, cfg)
        _apply_duration_guard(engine, cfg)
        _CHATTERBOX_ENGINE_CACHE[cache_key] = engine
    return _CHATTERBOX_ENGINE_CACHE[cache_key], args


# ---------------------------------------------------------------------------
# Model loader (lazy singleton)
# ---------------------------------------------------------------------------

_MODEL_CACHE: dict = {}


def _load_model(cfg: TTSConfig):
    """
    Lazy-load Habibi TTS model + vocoder.
    Caches by (model_repo, checkpoint_path) so the model is only loaded once
    even when processing many slides.
    """
    device = _resolve_device(cfg.device)
    cache_key = (cfg.model_repo, cfg.checkpoint_path, cfg.dialect, device)
    if cache_key in _MODEL_CACHE:
        return _MODEL_CACHE[cache_key]

    # ── import here to keep module importable even without habibi installed ──
    # load_model / load_vocoder / preprocess_ref_audio_text are in f5_tts —
    # habibi_tts delegates to them and only adds dialect-aware infer_process.
    try:
        from f5_tts.infer.utils_infer import (
            load_model,
            load_vocoder,
            preprocess_ref_audio_text,
        )
        from habibi_tts.infer.utils_infer import infer_process
        from hydra.utils import get_class
        from omegaconf import OmegaConf
        from importlib.resources import files as pkg_files
        from cached_path import cached_path
    except ImportError as e:
        raise ImportError(
            "Required packages missing. Run: pip install habibi-tts f5-tts\n"
            f"Original error: {e}"
        )

    print(f"[tts_engine] Loading Habibi-TTS ({cfg.dialect}) …")
    t0 = time.time()

    # f5_tts ships the shared arch config; habibi uses the same backbone
    cfg_path = str(pkg_files("f5_tts").joinpath("configs/F5TTS_v1_Base.yaml"))
    model_cfg = OmegaConf.load(cfg_path)
    model_cls = get_class(f"f5_tts.model.{model_cfg.model.backbone}")
    vocoder_name = model_cfg.model.mel_spec.mel_spec_type

    # Resolve checkpoint + vocab - always use Habibi weights
    if cfg.checkpoint_path:
        checkpoint = cfg.checkpoint_path
        vocab_file = ""  # f5_tts default vocab (fine for fine-tuned local ckpt)
    else:
        # Download Habibi Specialized EGY (or other dialect) weights from HF
        ckpt_step = 100000 if cfg.dialect in ("EGY", "UAE", "ALG", "IRQ") else 200000
        hf_base = f"hf://{cfg.model_repo}/Specialized/{cfg.dialect}"
        checkpoint = str(cached_path(f"{hf_base}/model_{ckpt_step}.safetensors"))
        vocab_file = str(cached_path(f"{hf_base}/vocab.txt"))

    model = load_model(
        model_cls,
        model_cfg.model.arch,
        checkpoint,          # ← Habibi Arabic weights
        mel_spec_type=vocoder_name,
        vocab_file=vocab_file,
        device=device,
    )
    vocoder = load_vocoder(vocoder_name=vocoder_name, device=device)

    entry = {
        "model":          model,
        "vocoder":        vocoder,
        "vocoder_name":   vocoder_name,
        "infer_process":  infer_process,   # habibi's dialect-aware version
        "preprocess_ref": preprocess_ref_audio_text,
    }

    _MODEL_CACHE[cache_key] = entry
    print(f"[tts_engine] Model loaded in {time.time() - t0:.1f}s")
    return entry


# ---------------------------------------------------------------------------
# Core synthesis
# ---------------------------------------------------------------------------

def _synthesise_chunk(
    text: str,
    model_entry: dict,
    cfg: TTSConfig,
) -> tuple[any, int]:
    """
    Synthesise a single text chunk.
    Returns (numpy_audio_array, sample_rate).
    """
    import numpy as np

    infer_process  = model_entry["infer_process"]
    model          = model_entry["model"]
    vocoder        = model_entry["vocoder"]
    vocoder_name   = model_entry["vocoder_name"]
    preprocess_ref = model_entry["preprocess_ref"]

    if cfg.ref_audio_path:
        ref_audio, ref_text = preprocess_ref(
            cfg.ref_audio_path,
            cfg.ref_audio_text or "",
        )
    else:
        ref_audio, ref_text = None, ""

    with _torchcodec_load_fallback():
        audio, sr, _ = infer_process(
            ref_audio=ref_audio,
            ref_text=ref_text,
            gen_text=text,
            model_obj=model,
            vocoder=vocoder,
            mel_spec_type=vocoder_name,
            speed=cfg.speed,
            device=_resolve_device(cfg.device),
        )

    return audio, sr


def _synthesise_narration(
    text: str,
    cfg: TTSConfig,
    model_entry: dict,
) -> tuple[any, int]:
    """
    Synthesise full narration, chunking if needed.
    Returns concatenated (numpy_audio, sample_rate).
    """
    import numpy as np

    chunks = _split_into_chunks(text, cfg.max_chunk_chars)
    audio_parts = []
    sr = cfg.sample_rate

    for i, chunk in enumerate(chunks):
        if not chunk.strip():
            continue
        audio, sr = _synthesise_chunk(chunk, model_entry, cfg)
        audio_parts.append(audio)
        # Small silence between chunks (0.15s) for natural breathing
        audio_parts.append(np.zeros(int(sr * 0.15), dtype=audio.dtype))

    if not audio_parts:
        return np.zeros(sr, dtype=np.float32), sr

    return np.concatenate(audio_parts), sr


# ---------------------------------------------------------------------------
# WAV writer
# ---------------------------------------------------------------------------

def _save_wav(audio, sr: int, path: Path) -> float:
    """Save numpy array to WAV, return duration in seconds."""
    import soundfile as sf
    sf.write(str(path), audio, sr)
    return len(audio) / sr


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def _slide_narration(slide: dict) -> str:
    for key in ("narration", "transcript", "voiceover"):
        narration = str(slide.get(key, "") or "").strip()
        if narration:
            return narration
    return str(slide.get("title", "") or "").strip() or "."


def _generate_audio_chatterbox(
    slides: list[dict],
    cfg: TTSConfig,
    skip_existing: bool,
    *,
    use_dahih_lora: bool = False,
) -> list[TTSResult]:
    module = _load_audio_gen_chatterbox_lora_module(cfg) if use_dahih_lora else _load_audio_gen_module(cfg)
    base_module = module.base if use_dahih_lora else module
    engine, args = _load_chatterbox_engine(module, cfg, use_dahih_lora=use_dahih_lora)
    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[TTSResult] = []
    for idx, slide in enumerate(slides):
        audio_path = output_dir / f"slide_{idx:03d}.wav"
        manifest_path = output_dir / f"slide_{idx:03d}.tts_manifest.json"
        narration = _slide_narration(slide)

        if skip_existing and audio_path.exists():
            duration = base_module.audio_duration(audio_path)
            print(f"[tts_engine] {idx:03d} â€” skip {cfg.backend} (exists, {duration:.1f}s)")
            _write_chatterbox_manifest(
                manifest_path,
                cfg=cfg,
                module=module,
                base_module=base_module,
                engine=engine,
                args=args,
                slide_index=idx,
                audio_path=audio_path,
                narration=narration,
                events=[],
                chunk_results=[],
                skipped=True,
            )
            results.append(TTSResult(audio_path, duration, idx, narration))
            continue

        work_dir = output_dir / f"slide_{idx:03d}_namaa"
        events = _prepare_chatterbox_events(base_module, narration, args)
        chunk_results = []
        print(f"[tts_engine] {idx:03d} â€” synthesising with {cfg.backend} ({len(events)} events)")

        chunk_idx = 1
        for event in events:
            if event.kind == "silence":
                chunk_path = work_dir / "chunks" / f"chunk_{chunk_idx:04d}_silence.wav"
                base_module.write_silence(chunk_path, event.duration_ms, engine.sample_rate, args.fade_ms)
                chunk_results.append(base_module.ChunkResult(
                    event_index=event.index,
                    chunk_index=chunk_idx,
                    kind="silence",
                    text=event.source,
                    cleaned_text="",
                    audio_path=str(chunk_path),
                    duration_sec=event.duration_ms / 1000.0,
                    status="ok",
                    attempts=0,
                ))
            else:
                chunk_results.extend(base_module.generate_speech_event(engine, event, chunk_idx, work_dir, args))
            chunk_idx += 1

        base_module.stitch(chunk_results, audio_path, args, engine.sample_rate)
        duration = base_module.audio_duration(audio_path)
        failed = sum(1 for row in chunk_results if row.status == "failed")
        _write_chatterbox_manifest(
            manifest_path,
            cfg=cfg,
            module=module,
            base_module=base_module,
            engine=engine,
            args=args,
            slide_index=idx,
            audio_path=audio_path,
            narration=narration,
            events=events,
            chunk_results=chunk_results,
            skipped=False,
        )
        print(f"[tts_engine] {idx:03d} â€” {cfg.backend} saved {audio_path} ({duration:.1f}s, failed chunks={failed})")
        results.append(TTSResult(audio_path, duration, idx, narration))

    return results


def generate_audio(
    slides: list[dict],
    cfg: TTSConfig = DEFAULT_TTS_CONFIG,
    skip_existing: bool = True,
) -> list[TTSResult]:
    """
    Generate TTS audio for a list of slides.

    Each slide dict must have a "narration" key with the Egyptian Arabic
    (+ code-switched English) text to synthesise.

    Args:
        slides:         Slide dicts (same list as passed to slide_renderer).
        cfg:            TTSConfig instance.
        skip_existing:  Skip slides whose audio file already exists.

    Returns:
        List of TTSResult (audio_path, duration, slide_index, text).
    """
    if cfg.backend in ALI_CHATTERBOX_LORA_BACKENDS:
        return _generate_audio_chatterbox(slides, cfg, skip_existing, use_dahih_lora=True)
    if cfg.backend == "namaa":
        return _generate_audio_chatterbox(slides, cfg, skip_existing)
    if cfg.backend != "habibi":
        raise ValueError(
            f"Unknown TTS backend: {cfg.backend!r}. "
            "Use 'ali_chatterbox_dahih_lora', 'namaa', or 'habibi'."
        )

    output_dir = Path(cfg.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Load model once
    model_entry = _load_model(cfg)

    results: list[TTSResult] = []

    for idx, slide in enumerate(slides):
        audio_path = output_dir / f"slide_{idx:03d}.wav"

        narration = _slide_narration(slide)

        if not narration:
            print(f"[tts_engine] {idx:03d} - no narration, generating silence placeholder")
            narration = "."   # produces near-silence; compositor pads as needed

        if skip_existing and audio_path.exists():
            import soundfile as sf
            info = sf.info(str(audio_path))
            duration = info.duration
            print(f"[tts_engine] {idx:03d} - skip (exists, {duration:.1f}s)")
            results.append(TTSResult(audio_path, duration, idx, narration))
            continue

        text = _preprocess_text(narration, cfg)
        print(f"[tts_engine] {idx:03d} - synthesising ({len(text)} chars) …")

        t0 = time.time()
        audio, sr = _synthesise_narration(text, cfg, model_entry)
        elapsed = time.time() - t0

        duration = _save_wav(audio, sr, audio_path)
        rtf = elapsed / duration if duration > 0 else 0
        print(f"[tts_engine] {idx:03d} - ✓ {duration:.1f}s audio  (RTF={rtf:.2f}, saved {audio_path})")

        results.append(TTSResult(audio_path, duration, idx, narration))

    return results


def generate_single(
    text: str,
    output_path: str | Path,
    cfg: TTSConfig = DEFAULT_TTS_CONFIG,
) -> TTSResult:
    """
    Convenience function to synthesise a single narration string.
    Useful for testing the TTS engine in isolation.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if cfg.backend in ALI_CHATTERBOX_LORA_BACKENDS:
        single_cfg = replace(cfg, output_dir=str(output_path.parent))
        result = _generate_audio_chatterbox([{"narration": text}], single_cfg, skip_existing=False, use_dahih_lora=True)[0]
        if result.audio_path != output_path:
            result.audio_path.replace(output_path)
        duration = _load_audio_gen_chatterbox_lora_module(cfg).base.audio_duration(output_path)
        return TTSResult(output_path, duration, -1, text)
    if cfg.backend == "namaa":
        single_cfg = replace(cfg, output_dir=str(output_path.parent))
        result = _generate_audio_chatterbox([{"narration": text}], single_cfg, skip_existing=False)[0]
        if result.audio_path != output_path:
            result.audio_path.replace(output_path)
        duration = _load_audio_gen_module(cfg).audio_duration(output_path)
        return TTSResult(output_path, duration, -1, text)
    if cfg.backend != "habibi":
        raise ValueError(
            f"Unknown TTS backend: {cfg.backend!r}. "
            "Use 'ali_chatterbox_dahih_lora', 'namaa', or 'habibi'."
        )

    model_entry = _load_model(cfg)
    text = _preprocess_text(text, cfg)

    audio, sr = _synthesise_narration(text, cfg, model_entry)
    duration   = _save_wav(audio, sr, output_path)

    return TTSResult(output_path, duration, -1, text)


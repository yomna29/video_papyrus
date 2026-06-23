# -*- coding: utf-8 -*-
"""
Generate narration with the NAMAA Dahih full fine-tuned T3 checkpoint.

This mirrors generate_narration_namaa_dahih_lora.py, but instead of merging a
LoRA adapter it loads FFT T3 weights from a Hugging Face repo or local folder.
Text cleaning, chunking, retries, silence insertion, and stitching are reused
from generate_narration.py.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from pathlib import Path
from typing import Optional

import generate_narration as base


SCRIPT_DIR = Path(__file__).resolve().parent
ROOT_DIR = SCRIPT_DIR.parent
DEFAULT_CACHE = ROOT_DIR / "models_cache" / "namaa_dahih_lora_hf"

FOUNDATION_REPO_ID = "NAMAA-Space/NAMAA-Egyptian-TTS"
FOUNDATION_T3_FILE = "t3_mtl23ls_v2.safetensors"
START_REPO_ID = "AliAbdallah/egyptian-arabic-tts-chatterbox"
START_CHECKPOINT_FILE = "model.safetensors"
DEFAULT_FFT_REPO = "YomnaGharib/namaa-dahih-egyptian-fft"
DEFAULT_FFT_SUBFOLDER = "latest"

FFT_WEIGHT_CANDIDATES = (
    "t3_fft_weights.safetensors",
    "model.safetensors",
    "t3.safetensors",
    "t3_model.safetensors",
    "pytorch_model.bin",
)


def _strip_t3_prefixes(state: dict) -> dict:
    if "text_emb.weight" in state:
        return state
    for prefix in ("t3.", "model.t3.", "module.t3.", "base_model.model.", "model."):
        prefixed = {key[len(prefix):]: value for key, value in state.items() if key.startswith(prefix)}
        if prefixed and any(key.endswith(".weight") for key in prefixed):
            if "text_emb.weight" in prefixed or any(key.startswith("tfmr.") for key in prefixed):
                return prefixed
    return state


def _resolve_local_or_hf_fft(repo_or_path: str, subfolder: str, revision: str, cache_dir: Path, token: str | None) -> tuple[Path, Path]:
    maybe_path = Path(repo_or_path).expanduser()
    if maybe_path.exists():
        fft_dir = maybe_path
        if subfolder and subfolder not in (".", "./"):
            fft_dir = fft_dir / subfolder
        fft_dir = fft_dir.resolve()
        for filename in FFT_WEIGHT_CANDIDATES:
            candidate = fft_dir / filename
            if candidate.exists():
                return fft_dir, candidate
        raise FileNotFoundError(
            f"No FFT checkpoint found in {fft_dir}. Tried: {', '.join(FFT_WEIGHT_CANDIDATES)}"
        )

    from huggingface_hub import hf_hub_download
    from huggingface_hub.utils import EntryNotFoundError

    safe_repo = repo_or_path.replace("/", "--")
    safe_subfolder = (subfolder or ".").replace("/", "_").replace("\\", "_").strip("._") or "root"
    download_dir = cache_dir / "manual_fft_downloads" / safe_repo / revision / safe_subfolder
    download_dir.mkdir(parents=True, exist_ok=True)

    prefix = "" if not subfolder or subfolder in (".", "./") else subfolder.strip("/\\") + "/"
    downloaded_weight = None
    for filename in FFT_WEIGHT_CANDIDATES:
        remote_name = prefix + filename
        try:
            path = Path(hf_hub_download(
                repo_id=repo_or_path,
                filename=remote_name,
                repo_type="model",
                revision=revision,
                cache_dir=str(cache_dir),
                local_dir=str(download_dir),
                local_dir_use_symlinks=False,
                token=token,
            ))
            downloaded_weight = path
            break
        except EntryNotFoundError:
            continue

    if downloaded_weight is None:
        raise FileNotFoundError(
            f"Could not find FFT checkpoint in {repo_or_path}/{subfolder}. "
            f"Tried: {', '.join(prefix + name for name in FFT_WEIGHT_CANDIDATES)}"
        )

    actual_dir = downloaded_weight.parent
    for optional in ("fft_metadata.json", "namaa_dahih_fft_metadata.json", "training_step.txt", "README.md"):
        with contextlib_suppress_entry_not_found():
            hf_hub_download(
                repo_id=repo_or_path,
                filename=prefix + optional,
                repo_type="model",
                revision=revision,
                cache_dir=str(cache_dir),
                local_dir=str(download_dir),
                local_dir_use_symlinks=False,
                token=token,
            )
    return actual_dir, downloaded_weight


class contextlib_suppress_entry_not_found:
    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        if exc_type is None:
            return False
        try:
            from huggingface_hub.utils import EntryNotFoundError
        except Exception:
            return False
        return issubclass(exc_type, EntryNotFoundError)


def _load_fft_state(path: Path, torch):
    if path.suffix == ".bin":
        state = torch.load(str(path), map_location="cpu")
    else:
        from safetensors.torch import load_file

        state = load_file(str(path), device="cpu")
    if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
        state = state["state_dict"]
    return _strip_t3_prefixes(state)


def _load_t3_state_into_model(model, state: dict, torch, device: str, label: str, strict: bool = False):
    if "text_emb.weight" in state:
        checkpoint_vocab = state["text_emb.weight"].shape[0]
        current_vocab = model.t3.text_emb.num_embeddings
        if checkpoint_vocab != current_vocab:
            print(f"  [{label}] Resizing text_emb: {current_vocab} -> {checkpoint_vocab}")
            model.t3.text_emb = torch.nn.Embedding(checkpoint_vocab, model.t3.dim).to(device)
            model.t3.text_head = torch.nn.Linear(
                model.t3.cfg.hidden_size,
                checkpoint_vocab,
                bias=False,
            ).to(device)

    state = {key: value.to(device) for key, value in state.items() if hasattr(value, "to")}
    missing, unexpected = model.t3.load_state_dict(state, strict=strict)
    print(f"  [{label}] loaded {len(state)} tensors. text_emb vocab: {model.t3.text_emb.num_embeddings}")
    if missing:
        print(f"  [{label}] missing keys: {len(missing)} (expected for partial FFT). First: {missing[:5]}")
    if unexpected:
        print(f"  [{label}] unexpected keys: {len(unexpected)}. First: {unexpected[:5]}")


class NamaaDahihFftEngine(base.NamaaEngine):
    def __init__(self, args):
        base.require_package("torch", "Run from Namaa_tts venv, then install torch.")
        base.require_package("torchaudio", "Run from Namaa_tts venv, then install torchaudio.")
        base.require_package("safetensors", "pip install safetensors")
        base.require_package("huggingface_hub", "pip install huggingface_hub")
        base.ensure_numba_cache_dir()

        try:
            from chatterbox import mtl_tts
        except ImportError as exc:
            raise SystemExit("Missing chatterbox. Run from the Namaa_tts environment.") from exc

        import torch
        from huggingface_hub import hf_hub_download, snapshot_download
        from safetensors.torch import load_file as load_safetensors

        self.torch = torch
        self.ta = base.require_package("torchaudio", "pip install torchaudio")
        self.args = args
        self.device = args.device if args.device else ("cuda" if torch.cuda.is_available() else "cpu")

        cache_dir = Path(args.model_cache).expanduser().resolve()
        cache_dir.mkdir(parents=True, exist_ok=True)
        token = args.hf_token or None

        print(f"Device: {self.device}")
        print("Loading Chatterbox base model ...")
        model = mtl_tts.ChatterboxMultilingualTTS.from_pretrained(device=self.device)
        print(f"  Base text_emb vocab: {model.t3.text_emb.num_embeddings}")

        if args.load_foundation_first:
            print("Loading NAMAA foundation T3 ...")
            foundation_dir = Path(snapshot_download(
                repo_id=args.foundation_repo,
                repo_type="model",
                revision=args.foundation_revision,
                cache_dir=str(cache_dir),
                allow_patterns=[args.foundation_t3_file],
                token=token,
            ))
            self._load_t3_checkpoint(foundation_dir / args.foundation_t3_file, model, load_safetensors, torch, self.device)
            print(f"  Foundation loaded. text_emb vocab: {model.t3.text_emb.num_embeddings}")

        print("Loading AliAbdallah starting checkpoint ...")
        if args.start_checkpoint_path:
            start_checkpoint = Path(args.start_checkpoint_path).expanduser().resolve()
            if not start_checkpoint.exists():
                raise FileNotFoundError(f"Start checkpoint not found: {start_checkpoint}")
        else:
            start_checkpoint = Path(hf_hub_download(
                repo_id=args.start_checkpoint_repo,
                filename=args.start_checkpoint_file,
                repo_type="model",
                revision=args.start_checkpoint_revision,
                cache_dir=str(cache_dir),
                token=token,
            ))

        start_state = self._extract_t3_state(load_safetensors(str(start_checkpoint), device=self.device))
        _load_t3_state_into_model(model, start_state, torch, self.device, "AliAbdallah", strict=True)

        if not args.no_fft:
            print(f"Downloading FFT checkpoint: {args.fft_repo}/{args.fft_subfolder} ...")
            fft_dir, fft_weights = _resolve_local_or_hf_fft(
                args.fft_repo,
                args.fft_subfolder,
                args.fft_revision,
                cache_dir,
                token,
            )
            print(f"Applying FFT checkpoint: {fft_weights}")
            meta = None
            for meta_name in ("fft_metadata.json", "namaa_dahih_fft_metadata.json"):
                meta_path = fft_dir / meta_name
                if meta_path.exists():
                    meta = json.loads(meta_path.read_text(encoding="utf-8"))
                    break
            if meta:
                print(f"  FFT metadata: step={meta.get('step', '?')} dataset={meta.get('dataset', '?')}")
            fft_state = _load_fft_state(fft_weights, torch)
            _load_t3_state_into_model(model, fft_state, torch, self.device, "Dahih FFT", strict=False)
        else:
            print("No FFT requested; running AliAbdallah checkpoint only.")

        model.t3.to(self.device).eval()
        self.model = model
        self.sample_rate = model.sr


def parse_args(argv: Optional[list[str]] = None):
    parser = argparse.ArgumentParser(description="Generate narration with AliAbdallah Chatterbox plus Dahih FFT weights.")
    parser.add_argument("--input", required=True, help="JSON file with transcript_text.")
    parser.add_argument("--field", default="transcript_text", help="JSON text field name.")
    parser.add_argument("--output-dir", default=str(base.DEFAULT_OUTPUTS))
    parser.add_argument("--run-name", default="")
    parser.add_argument("--reference", default=str(base.DEFAULT_REF), help="Speaker reference wav.")
    parser.add_argument("--model-cache", default=str(DEFAULT_CACHE))
    parser.add_argument("--device", default="", help="cuda, cpu, or empty for auto.")
    parser.add_argument("--hf-token", default="", help="Optional Hugging Face token.")

    parser.add_argument("--start-checkpoint-repo", default=START_REPO_ID)
    parser.add_argument("--start-checkpoint-file", default=START_CHECKPOINT_FILE)
    parser.add_argument("--start-checkpoint-revision", default="main")
    parser.add_argument("--start-checkpoint-path", default="", help="Optional local AliAbdallah .safetensors path.")

    parser.add_argument("--fft-repo", default=DEFAULT_FFT_REPO, help="HF model repo or local FFT directory.")
    parser.add_argument("--fft-subfolder", default=DEFAULT_FFT_SUBFOLDER)
    parser.add_argument("--fft-revision", default="main")
    parser.add_argument("--no-fft", action="store_true")

    parser.add_argument("--load-foundation-first", action="store_true", help="Load NAMAA foundation T3 before AliAbdallah.")
    parser.add_argument("--foundation-repo", default=FOUNDATION_REPO_ID)
    parser.add_argument("--foundation-t3-file", default=FOUNDATION_T3_FILE)
    parser.add_argument("--foundation-revision", default="main")

    parser.add_argument("--punctuation-mode", choices=["pause", "keep", "remove"], default="pause")
    parser.add_argument("--pause-ms", type=int, default=200)
    parser.add_argument("--transition-ms", type=int, default=400)
    parser.add_argument("--comma-pause-ms", type=int, default=120)
    parser.add_argument("--stop-pause-ms", type=int, default=240)
    parser.add_argument("--min-chars", type=int, default=0, help="Merge speech chunks shorter than this many characters. Default 0 disables merging.")
    parser.add_argument("--max-chars", type=int, default=150)
    parser.add_argument("--keep-parentheses", action="store_true")
    parser.add_argument("--keep-diacritics", action="store_true")
    parser.add_argument("--keep-quotes", action="store_true")

    parser.add_argument("--retries", type=int, default=4)
    parser.add_argument("--split-retry-passes", type=int, default=1)
    parser.add_argument("--min-split-chars", type=int, default=55)
    parser.add_argument("--retry-sleep-sec", type=float, default=0.2)
    parser.add_argument("--fade-ms", type=int, default=8)
    parser.add_argument("--peak-normalize", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--peak-target", type=float, default=0.95)
    parser.add_argument("--clean-only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    args.reference = Path(args.reference).expanduser().resolve()
    args.model_cache = str(Path(args.model_cache).expanduser().resolve())
    if not args.reference.exists() and not args.clean_only:
        raise FileNotFoundError(f"Reference WAV not found: {args.reference}")

    run_name = args.run_name or datetime.now().strftime("dahih_fft_%Y-%m-%d_%H-%M-%S")
    run_dir = Path(args.output_dir).expanduser().resolve() / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output dir: {run_dir}")

    events = base.prepare_events(args)
    print(f"Prepared {len(events)} events/chunks from cleaned input.")
    clean_preview = [
        {"index": e.index, "kind": e.kind, "text": e.text, "duration_ms": e.duration_ms}
        for e in events
    ]
    (run_dir / "cleaned_events.json").write_text(
        json.dumps(clean_preview, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    if args.clean_only:
        print(f"Wrote cleaned events: {run_dir / 'cleaned_events.json'}")
        return 0

    engine = NamaaDahihFftEngine(args)
    results: list[base.ChunkResult] = []
    chunk_idx = 1
    for event in events:
        if event.kind == "silence":
            out_path = run_dir / "chunks" / f"chunk_{chunk_idx:04d}_silence.wav"
            base.write_silence(out_path, event.duration_ms, engine.sample_rate, args.fade_ms)
            results.append(base.ChunkResult(
                event_index=event.index,
                chunk_index=chunk_idx,
                kind="silence",
                text=event.source,
                cleaned_text="",
                audio_path=str(out_path),
                duration_sec=event.duration_ms / 1000.0,
                status="ok",
                attempts=0,
            ))
        else:
            results.extend(base.generate_speech_event(engine, event, chunk_idx, run_dir, args))
        chunk_idx += 1
        ok = sum(1 for r in results if r.status == "ok")
        failed = sum(1 for r in results if r.status == "failed")
        print(f"[{chunk_idx - 1}/{len(events)}] ok={ok} failed={failed}")

    base.save_csv(results, run_dir / "chunks.csv")
    failed = [r.__dict__ for r in results if r.status == "failed"]
    (run_dir / "failed_chunks.json").write_text(
        json.dumps(failed, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    base.stitch(results, run_dir / "final.wav", args, engine.sample_rate)
    print(f"Final WAV: {run_dir / 'final.wav'}")
    print(f"Chunk log: {run_dir / 'chunks.csv'}")
    if failed:
        print(f"Failed chunks: {len(failed)}. See {run_dir / 'failed_chunks.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

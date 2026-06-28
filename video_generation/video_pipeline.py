"""
video_pipeline.py
-----------------
Orchestrator for the Papyrus video generation pipeline.

Connects your existing content parser output (structured markdown/JSON)
to the three sub-modules:

    slide_renderer   →  silent Manim MP4s per slide
    tts_engine       →  WAV audio per slide (Namaa Dahih LoRA by default)
    video_compositor →  final composed MP4

─────────────────────────────────────────────────────────────────
INPUT CONTRACT
─────────────────────────────────────────────────────────────────
The pipeline accepts two equivalent input formats from your parser:

Format A — pre-structured slide list (preferred):
    [
        {
            "title":      str,
            "bullets":    list[str],
            "concepts":   list[str],
            "narration":  str,          # Egyptian Arabic + code-switched EN
            "layout":     str,
            "equation":   str | None,
            "code":       str | None,
        },
        ...
    ]

Format B — raw parsed markdown string (pipeline auto-structures via LLM):
    The pipeline calls `_auto_structure_slides()` which uses GPT-OSS-20B
    (already in your pipeline) to convert the markdown into Format A.

─────────────────────────────────────────────────────────────────
OUTPUT
─────────────────────────────────────────────────────────────────
    Path to final MP4  (e.g. "output/lecture_video.mp4")

─────────────────────────────────────────────────────────────────
USAGE EXAMPLES
─────────────────────────────────────────────────────────────────

# From pre-structured slides (your parser already produces this):
from video_pipeline import VideoPipeline, PipelineConfig
pipeline = VideoPipeline()
output = pipeline.run(slides=my_slides_list)

# From raw markdown:
output = pipeline.run(markdown=my_markdown_string)

# With custom configs:
from slide_renderer import RendererConfig
from tts_engine import TTSConfig
from video_compositor import CompositorConfig

pipeline = VideoPipeline(
    renderer_cfg  = RendererConfig(quality="high_quality"),
    tts_cfg       = TTSConfig(ref_audio_path="my_voice.wav",
                              ref_audio_text="مرجع الصوت"),
    compositor_cfg= CompositorConfig(transition="fade",
                                     output_path="output/my_lecture.mp4"),
)
output = pipeline.run(slides=my_slides_list)

# Preview a single slide (fast iteration):
output = pipeline.preview_slide(slide=my_slides_list[3], idx=3)
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Optional

from slide_renderer import RendererConfig, DEFAULT_CONFIG as DEFAULT_RENDERER_CFG, render_slides
from tts_engine import TTSConfig, DEFAULT_TTS_CONFIG, generate_audio
from video_compositor import CompositorConfig, DEFAULT_COMPOSITOR_CONFIG, compose_video, compose_single_slide


# ---------------------------------------------------------------------------
# Pipeline config
# ---------------------------------------------------------------------------

@dataclass
class PipelineConfig:
    # Convenience path prefix — all sub-module dirs default under this
    base_dir: str = "papyrus_output"

    # If True, already-rendered slides and audio are reused (fast re-runs)
    skip_existing: bool = True

    # If True, use the LLM auto-structurer for raw markdown input
    # If False, raw markdown input raises an error
    auto_structure: bool = True

    # LLM endpoint for auto-structuring (your existing GPT-OSS-20B FastAPI)
    llm_endpoint: str = "http://127.0.0.1:8000/structure_slides"

    # If True, render slides in parallel (requires joblib)
    parallel_render: bool = False
    n_jobs: int = 2


# ---------------------------------------------------------------------------
# Auto-structurer (raw markdown → slide list)
# ---------------------------------------------------------------------------

_STRUCTURE_SYSTEM_PROMPT = """\
You are a slide structuring assistant for Papyrus, an Egyptian Arabic educational platform.

Given a lecture markdown document, convert it into a JSON array of slide objects.
Each slide object must have these fields:
  - title:      string (concise, can be Arabic or English)
  - layout:     one of ["section_break", "title_only", "title_bullets", "concept", "equation", "code"]
  - bullets:    list of strings (supporting points, for "title_bullets" and "concept")
  - concepts:   list of strings (key terms to draw-on, for "concept" layout only)
  - equation:   LaTeX string or null (for "equation" layout only)
  - code:       code string or null (for "code" layout only)
  - code_language: string default "python"
  - narration:  Egyptian Arabic string with English technical terms kept in Latin script.
                This is what will be read aloud. Should sound like an engaging educator,
                not a formal text. Use the "Dahih" YouTube style as a reference tone.

Rules:
  - First slide should be layout "section_break" (chapter/topic title).
  - Use "concept" layout when introducing 2-5 key terms.
  - Use "equation" layout whenever a formula is present.
  - Use "code" layout for code examples.
  - Default to "title_bullets" for explanatory slides.
  - Narration must be in Egyptian Arabic dialect (عامية مصرية) with English technical words
    code-switched naturally, e.g. "النهارده حنتكلم عن الـ gradient descent وإزاي بيشتغل"
  - Output ONLY valid JSON — no markdown fences, no preamble.
"""


def _auto_structure_slides(markdown: str, cfg: PipelineConfig) -> list[dict]:
    """
    Call the existing GPT-OSS-20B endpoint to convert markdown → slide list.
    Falls back to a simple rule-based structurer if the endpoint is unavailable.
    """
    import urllib.request, urllib.error

    payload = json.dumps({
        "system": _STRUCTURE_SYSTEM_PROMPT,
        "user": markdown,
    }).encode("utf-8")

    try:
        req = urllib.request.Request(
            cfg.llm_endpoint,
            data=payload,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=120) as resp:
            response_text = resp.read().decode("utf-8")
        slides = json.loads(response_text)
        if isinstance(slides, list):
            return slides
        # Some endpoints wrap in {"slides": [...]}
        if isinstance(slides, dict) and "slides" in slides:
            return slides["slides"]
        raise ValueError(f"Unexpected LLM response shape: {type(slides)}")

    except (urllib.error.URLError, Exception) as e:
        print(f"[pipeline] LLM endpoint unavailable ({e}). Using fallback structurer.")
        return _fallback_structure(markdown)


def _fallback_structure(markdown: str) -> list[dict]:
    """
    Simple rule-based markdown → slides conversion.
    Used when the LLM endpoint is unreachable.
    Splits on H1/H2 headings.
    """
    import re

    lines = markdown.splitlines()
    slides: list[dict] = []
    current_title = "المحاضرة"
    current_bullets: list[str] = []
    current_narration_parts: list[str] = []
    is_first = True
    saw_heading = False

    def _flush():
        nonlocal current_title, current_bullets, current_narration_parts, is_first
        if is_first:
            slides.append({
                "title":     current_title,
                "layout":    "section_break",
                "bullets":   [],
                "concepts":  [],
                "narration": current_title,
            })
            is_first = False
        elif current_title or current_bullets:
            slides.append({
                "title":     current_title,
                "layout":    "title_bullets",
                "bullets":   current_bullets[:],
                "concepts":  [],
                "narration": " ".join(current_narration_parts) or current_title,
            })
        current_bullets.clear()
        current_narration_parts.clear()

    for line in lines:
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("# "):
            saw_heading = True
            _flush()
            current_title = stripped[2:].strip()
        elif stripped.startswith("## "):
            saw_heading = True
            _flush()
            current_title = stripped[3:].strip()
        elif stripped.startswith(("- ", "* ", "• ")):
            current_bullets.append(stripped[2:].strip())
        else:
            current_narration_parts.append(stripped)

    _flush()

    if not saw_heading and markdown.strip():
        import textwrap

        chunks = textwrap.wrap(
            re.sub(r"\s+", " ", markdown).strip(),
            width=850,
            break_long_words=False,
            break_on_hyphens=False,
        )
        title = chunks[0][:64].strip(" .،,") if chunks else "المحاضرة"
        slides = [{
            "title": title or "المحاضرة",
            "layout": "section_break",
            "bullets": [],
            "concepts": [],
            "narration": title or "المحاضرة",
        }]
        for idx, chunk in enumerate(chunks, start=1):
            slides.append({
                "title": f"جزء {idx}",
                "layout": "title_bullets",
                "bullets": [],
                "concepts": [],
                "narration": chunk,
            })

    # Ensure at least one section_break at start
    if slides and slides[0].get("layout") != "section_break":
        slides.insert(0, {
            "title":    slides[0].get("title", "المحاضرة"),
            "layout":   "section_break",
            "bullets":  [],
            "concepts": [],
            "narration": slides[0].get("title", "المحاضرة"),
        })

    return slides


# ---------------------------------------------------------------------------
# Config builder (apply base_dir to sub-module configs)
# ---------------------------------------------------------------------------

def _build_configs(
    pipeline_cfg: PipelineConfig,
    renderer_cfg: Optional[RendererConfig],
    tts_cfg: Optional[TTSConfig],
    compositor_cfg: Optional[CompositorConfig],
) -> tuple[RendererConfig, TTSConfig, CompositorConfig]:
    base = Path(pipeline_cfg.base_dir)

    if renderer_cfg is None:
        renderer_cfg = RendererConfig(output_dir=str(base / "scenes"))

    if tts_cfg is None:
        tts_cfg = TTSConfig(output_dir=str(base / "audio"))

    if compositor_cfg is None:
        compositor_cfg = CompositorConfig(
            output_path=str(base / "output" / "final_video.mp4"),
            temp_dir=str(base / "output" / "tmp"),
        )

    return renderer_cfg, tts_cfg, compositor_cfg


# ---------------------------------------------------------------------------
# Main pipeline class
# ---------------------------------------------------------------------------

class VideoPipeline:
    """
    End-to-end video generation pipeline for Papyrus.

    Connects your existing content parser to slide rendering, TTS,
    and final video composition.
    """

    def __init__(
        self,
        pipeline_cfg:   PipelineConfig     = PipelineConfig(),
        renderer_cfg:   Optional[RendererConfig]    = None,
        tts_cfg:        Optional[TTSConfig]          = None,
        compositor_cfg: Optional[CompositorConfig]   = None,
    ):
        self.pipeline_cfg = pipeline_cfg
        self.renderer_cfg, self.tts_cfg, self.compositor_cfg = _build_configs(
            pipeline_cfg, renderer_cfg, tts_cfg, compositor_cfg
        )

    # ── Main entry point ────────────────────────────────────────────────────

    def run(
        self,
        slides: Optional[list[dict]] = None,
        markdown: Optional[str] = None,
    ) -> Path:
        """
        Run the full pipeline.

        Args:
            slides:   Pre-structured slide list (Format A). Takes priority.
            markdown: Raw markdown string (Format B). Auto-structured if slides=None.

        Returns:
            Path to the final composed MP4.
        """
        if slides is None and markdown is None:
            raise ValueError("Provide either `slides` (list[dict]) or `markdown` (str).")

        t_start = time.time()

        # ── 1. Structure slides ────────────────────────────────────────────
        if slides is None:
            print("[pipeline] Auto-structuring markdown into slides …")
            slides = _auto_structure_slides(markdown, self.pipeline_cfg)
            print(f"[pipeline] Structured into {len(slides)} slides")

        self._validate_slides(slides)
        print(f"[pipeline] Processing {len(slides)} slides")

        # ── 2. Render silent Manim scenes ──────────────────────────────────
        print("\n[pipeline] ── Stage 1: Slide rendering ──────────────────")
        video_paths = render_slides(
            slides,
            cfg=self.renderer_cfg,
            skip_existing=self.pipeline_cfg.skip_existing,
        )

        # ── 3. Generate TTS audio ──────────────────────────────────────────
        print("\n[pipeline] ── Stage 2: TTS audio generation ─────────────")
        audio_results = generate_audio(
            slides,
            cfg=self.tts_cfg,
            skip_existing=self.pipeline_cfg.skip_existing,
        )

        # ── 4. Compose final video ─────────────────────────────────────────
        print("\n[pipeline] ── Stage 3: Video composition ─────────────────")
        output_path = compose_video(
            video_paths,
            audio_results,
            cfg=self.compositor_cfg,
        )

        elapsed = time.time() - t_start
        print(f"\n[pipeline] ✓ Done in {elapsed:.1f}s → {output_path}")

        return output_path

    # ── Preview a single slide ───────────────────────────────────────────────

    def preview_slide(self, slide: dict, idx: int = 0) -> Path:
        """
        Render and compose a single slide for quick iteration.
        Output goes to <base_dir>/preview/slide_<idx>.mp4
        """
        from slide_renderer import render_slides, RendererConfig
        from tts_engine import generate_audio, TTSConfig

        preview_dir = Path(self.pipeline_cfg.base_dir) / "preview"
        preview_dir.mkdir(parents=True, exist_ok=True)

        # Use low quality for speed
        preview_renderer_cfg = RendererConfig(
            output_dir=str(preview_dir / "scenes"),
            quality="low_quality",
        )
        preview_tts_cfg = replace(
            self.tts_cfg,
            output_dir=str(preview_dir / "audio"),
        )

        [video_path]  = render_slides([slide], cfg=preview_renderer_cfg, skip_existing=False)
        [audio_result] = generate_audio([slide], cfg=preview_tts_cfg, skip_existing=False)

        output_path = preview_dir / f"slide_{idx:03d}_preview.mp4"
        compose_single_slide(
            video_path, audio_result.audio_path, audio_result.duration,
            output_path, self.compositor_cfg,
        )
        print(f"[pipeline] Preview → {output_path}")
        return output_path

    # ── From file ──────────────────────────────────────────────────────────

    def run_from_json(self, json_path: str | Path) -> Path:
        """Load slide list from a JSON file and run the pipeline."""
        path = Path(json_path)
        with open(path, encoding="utf-8") as f:
            slides = json.load(f)
        return self.run(slides=slides)

    def run_from_markdown(self, md_path: str | Path) -> Path:
        """Load markdown from a file and run the pipeline."""
        path = Path(md_path)
        markdown = path.read_text(encoding="utf-8")
        return self.run(markdown=markdown)

    # ── Validation ────────────────────────────────────────────────────────

    @staticmethod
    def _validate_slides(slides: list[dict]) -> None:
        valid_layouts = {
            "section_break", "title_only", "title_bullets",
            "concept", "equation", "code",
        }
        for i, slide in enumerate(slides):
            if "title" not in slide:
                raise ValueError(f"Slide {i} missing required field 'title'")
            layout = slide.get("layout", "title_bullets")
            if layout not in valid_layouts:
                print(f"[pipeline] Warning: slide {i} has unknown layout '{layout}', defaulting to 'title_bullets'")
                slide["layout"] = "title_bullets"
            # Ensure list fields exist
            slide.setdefault("bullets", [])
            slide.setdefault("concepts", [])
            slide.setdefault("narration", slide.get("title", ""))


def _coerce_json_input(obj) -> tuple[Optional[list[dict]], Optional[str]]:
    """
    Accept either structured slides or a transcript JSON object from audio_gen.

    Structured:
      [ {...slide...}, ... ]
      {"slides": [ {...slide...}, ... ]}

    Transcript:
      {"transcript_text": "..."}
      {"markdown": "..."} / {"text": "..."} / {"content": "..."}
    """
    if isinstance(obj, list):
        return obj, None

    if isinstance(obj, dict):
        slides = obj.get("slides")
        if isinstance(slides, list):
            return slides, None

        for key in ("transcript_text", "markdown", "text", "content"):
            value = obj.get(key)
            if isinstance(value, str) and value.strip():
                return None, value

    raise ValueError(
        "--json must be either a slide list, {'slides': [...]}, or a transcript object "
        "with one of: transcript_text, markdown, text, content."
    )


# ---------------------------------------------------------------------------
# CLI entrypoint
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Papyrus Video Pipeline")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--json",     type=str, help="Path to structured slides JSON")
    group.add_argument("--markdown", type=str, help="Path to markdown file")
    group.add_argument("--slides-stdin", action="store_true",
                       help="Read slides JSON from stdin")

    parser.add_argument("--output",   type=str, default="papyrus_output/output/final_video.mp4")
    parser.add_argument("--quality",  type=str, default="medium_quality",
                        choices=["low_quality", "medium_quality", "high_quality"])
    parser.add_argument("--ref-audio", type=str, default=None,
                        help="Path to reference audio file for voice cloning")
    parser.add_argument("--ref-text",  type=str, default=None,
                        help="Transcript of reference audio")
    parser.add_argument("--tts-backend", type=str, default="ali_chatterbox_dahih_lora",
                        choices=["ali_chatterbox_dahih_lora", "namaa_dahih_lora", "namaa", "habibi"],
                        help="TTS backend. Default uses AliAbdallah Chatterbox plus Dahih LoRA.")
    parser.add_argument("--device", type=str, default="",
                        help="TTS device: cuda, cpu, or empty for auto")
    parser.add_argument("--tts-model-cache-dir", type=str, default=None,
                        help="Existing Hugging Face/model cache directory for TTS backends.")
    parser.add_argument("--namaa-finetuned", action=argparse.BooleanOptionalAction, default=True,
                        help="Use the AliAbdallah fine-tuned Chatterbox checkpoint")
    parser.add_argument("--namaa-checkpoint-path", type=str, default="",
                        help="Local Namaa fine-tuned .safetensors checkpoint")
    parser.add_argument("--namaa-checkpoint-repo", type=str, default="",
                        help="Hugging Face repo containing a Namaa fine-tuned checkpoint")
    parser.add_argument("--namaa-checkpoint-file", type=str, default="model.safetensors")
    parser.add_argument("--namaa-checkpoint-revision", type=str, default="main")
    parser.add_argument("--namaa-lora-adapter-repo", type=str,
                        default="YomnaGharib/namaa-dahih-egyptian-lora")
    parser.add_argument("--namaa-lora-adapter-subfolder", type=str, default="latest")
    parser.add_argument("--namaa-lora-adapter-revision", type=str, default="main")
    parser.add_argument("--namaa-lora-no-adapter", action="store_true",
                        help="Debug only: run AliAbdallah checkpoint without the Dahih LoRA adapter.")
    parser.add_argument("--namaa-lora-hf-token", type=str, default="",
                        help="Optional Hugging Face token for private adapter/checkpoint downloads.")
    parser.add_argument("--namaa-lora-load-foundation-first", action="store_true",
                        help="Load NAMAA foundation T3 before the AliAbdallah start checkpoint.")
    parser.add_argument("--tts-generation-preset", type=str, default="conservative",
                        choices=["default", "conservative", "exaggerated"],
                        help="TTS sampling preset. Default uses safer conservative variants.")
    parser.add_argument("--tts-max-chars", type=int, default=320,
                        help="Max characters per TTS chunk. Default: 320.")
    parser.add_argument("--tts-min-chars", type=int, default=100,
                        help="Merge speech chunks shorter than this when possible. Default: 100.")
    parser.add_argument("--tts-max-duration-guard", action=argparse.BooleanOptionalAction, default=True,
                        help="Reject and retry speech chunks that are suspiciously long. Default: true.")
    parser.add_argument("--tts-max-duration-min-sec", type=float, default=4.0,
                        help="Minimum allowed max-duration limit for short text. Default: 4.0.")
    parser.add_argument("--tts-max-duration-padding-sec", type=float, default=1.5,
                        help="Extra seconds added to estimated max duration. Default: 1.5.")
    parser.add_argument("--tts-max-duration-chars-per-sec", type=float, default=7.5,
                        help="Expected slow speech rate for max-duration guard. Lower is more lenient. Default: 7.5.")
    parser.add_argument("--tts-retries", type=int, default=4,
                        help="Retries per TTS chunk. Default: 4.")
    parser.add_argument("--tts-split-retry-passes", type=int, default=1,
                        help="How many times to split a failed chunk into smaller pieces. Default: 1.")
    parser.add_argument("--tts-min-split-chars", type=int, default=55,
                        help="Smallest retry chunk size. Default: 55.")
    parser.add_argument("--tts-pause-ms", type=int, default=200,
                        help="Pause marker duration in ms. Default: 200.")
    parser.add_argument("--tts-comma-pause-ms", type=int, default=120,
                        help="Comma pause duration in ms. Default: 120.")
    parser.add_argument("--tts-stop-pause-ms", type=int, default=240,
                        help="Sentence stop pause duration in ms. Default: 240.")
    parser.add_argument("--transition", type=str, default="fade",
                        choices=["none", "fade"])
    parser.add_argument("--no-cache", action="store_true",
                        help="Re-render even if outputs already exist")
    parser.add_argument("--base-dir", type=str, default="papyrus_output")
    parser.add_argument("--preview",  type=int, default=None,
                        metavar="N", help="Preview only slide N (0-indexed)")

    args = parser.parse_args()

    pipeline = VideoPipeline(
        pipeline_cfg   = PipelineConfig(
            base_dir       = args.base_dir,
            skip_existing  = not args.no_cache,
        ),
        renderer_cfg   = RendererConfig(
            output_dir = str(Path(args.base_dir) / "scenes"),
            quality    = args.quality,
        ),
        tts_cfg        = TTSConfig(
            backend        = args.tts_backend,
            output_dir     = str(Path(args.base_dir) / "audio"),
            ref_audio_path = args.ref_audio,
            ref_audio_text = args.ref_text,
            device         = args.device,
            model_cache_dir = args.tts_model_cache_dir,
            namaa_finetuned = args.namaa_finetuned,
            namaa_checkpoint_path = args.namaa_checkpoint_path,
            namaa_checkpoint_repo = args.namaa_checkpoint_repo,
            namaa_checkpoint_file = args.namaa_checkpoint_file,
            namaa_checkpoint_revision = args.namaa_checkpoint_revision,
            namaa_lora_adapter_repo = args.namaa_lora_adapter_repo,
            namaa_lora_adapter_subfolder = args.namaa_lora_adapter_subfolder,
            namaa_lora_adapter_revision = args.namaa_lora_adapter_revision,
            namaa_lora_no_adapter = args.namaa_lora_no_adapter,
            namaa_lora_hf_token = args.namaa_lora_hf_token,
            namaa_lora_load_foundation_first = args.namaa_lora_load_foundation_first,
            generation_preset = args.tts_generation_preset,
            max_chunk_chars = args.tts_max_chars,
            min_chunk_chars = args.tts_min_chars,
            max_duration_guard = args.tts_max_duration_guard,
            max_duration_min_sec = args.tts_max_duration_min_sec,
            max_duration_padding_sec = args.tts_max_duration_padding_sec,
            max_duration_chars_per_sec = args.tts_max_duration_chars_per_sec,
            retries = args.tts_retries,
            split_retry_passes = args.tts_split_retry_passes,
            min_split_chars = args.tts_min_split_chars,
            pause_ms = args.tts_pause_ms,
            comma_pause_ms = args.tts_comma_pause_ms,
            stop_pause_ms = args.tts_stop_pause_ms,
        ),
        compositor_cfg = CompositorConfig(
            output_path = args.output,
            temp_dir    = str(Path(args.base_dir) / "output" / "tmp"),
            transition  = args.transition,
        ),
    )

    # Load slides
    md = None
    if args.json:
        raw_json = json.loads(Path(args.json).read_text(encoding="utf-8"))
        slides, md = _coerce_json_input(raw_json)
    elif args.markdown:
        md = Path(args.markdown).read_text(encoding="utf-8")
        slides = None  # pipeline will auto-structure
    elif args.slides_stdin:
        import sys
        slides = json.load(sys.stdin)
    else:
        slides = None
        md = None

    if args.preview is not None:
        if slides is None:
            if md is None:
                raise ValueError("--preview requires structured slides or transcript/markdown text")
            print("[pipeline] Auto-structuring input into slides for preview …")
            slides = _auto_structure_slides(md, pipeline.pipeline_cfg)
            print(f"[pipeline] Structured into {len(slides)} slides")
            pipeline._validate_slides(slides)
        if args.preview < 0 or args.preview >= len(slides):
            raise IndexError(f"--preview {args.preview} out of range for {len(slides)} slides")
        pipeline.preview_slide(slides[args.preview], idx=args.preview)
    elif md is not None:
        pipeline.run(markdown=md)
    else:
        pipeline.run(slides=slides)

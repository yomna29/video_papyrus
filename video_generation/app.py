from __future__ import annotations

import json
import os
import re
import shutil
import importlib.util
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from document_to_video_json import convert as convert_text_services_file
from slide_renderer import RendererConfig
from tts_engine import TTSConfig
from video_compositor import CompositorConfig
from video_pipeline import PipelineConfig, VideoPipeline


APP_DIR = Path(__file__).resolve().parent
DEFAULT_OUTPUT_DIR = Path(os.getenv("VIDEO_OUTPUT_DIR", APP_DIR / "outputs"))
DEFAULT_MODEL_CACHE = os.getenv("VIDEO_MODEL_CACHE", str(APP_DIR / "models_cache" / "namaa_dahih_lora_hf"))
DEFAULT_REFERENCE_WAV = os.getenv("VIDEO_REFERENCE_WAV", str(APP_DIR / "reference.wav"))
DEFAULT_AUDIO_BACKEND_DIR = os.getenv("VIDEO_AUDIO_BACKEND_DIR", str(APP_DIR / "audio_backend"))


app = FastAPI(title="Papyrus Video Generation Service")


class VideoRequest(BaseModel):
    slides: list[dict[str, Any]] | None = None
    markdown: str | None = None
    output_name: str = "final_video.mp4"
    quality: Literal["low_quality", "medium_quality", "high_quality"] = "medium_quality"
    transition: Literal["none", "fade"] = "fade"
    no_cache: bool = True
    preview: int | None = None
    ref_audio: str | None = None
    ref_text: str | None = None
    device: str = ""
    tts_backend: Literal["ali_chatterbox_dahih_lora", "namaa_dahih_lora", "namaa", "habibi"] = "ali_chatterbox_dahih_lora"
    tts_model_cache_dir: str | None = None
    tts_generation_preset: Literal["default", "conservative", "exaggerated"] = "conservative"
    tts_max_chars: int = Field(default=320, ge=80)
    tts_min_chars: int = Field(default=100, ge=0)
    tts_retries: int = Field(default=4, ge=0)
    tts_max_duration_guard: bool = True


class TextServicesConvertRequest(BaseModel):
    payload: dict[str, Any]
    topic_title: str = ""
    mode: Literal["short", "medium", "detailed"] = "medium"
    max_slides: int | None = None
    llm_endpoint: str = ""


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", name.strip())
    if not cleaned:
        cleaned = "final_video.mp4"
    if not cleaned.lower().endswith(".mp4"):
        cleaned += ".mp4"
    return cleaned


def _run_id() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _service_paths(run_id: str, output_name: str) -> tuple[Path, Path]:
    base_dir = DEFAULT_OUTPUT_DIR / run_id
    output_path = base_dir / "output" / _safe_filename(output_name)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    return base_dir, output_path


def _reference_path(req: VideoRequest) -> str | None:
    candidate = req.ref_audio or DEFAULT_REFERENCE_WAV
    if not candidate:
        return None
    path = Path(candidate)
    if not path.is_absolute():
        path = (APP_DIR / path).resolve()
    return str(path)


def _model_cache_path(req: VideoRequest) -> str | None:
    candidate = req.tts_model_cache_dir or DEFAULT_MODEL_CACHE
    if not candidate:
        return None
    path = Path(candidate)
    if not path.is_absolute():
        path = (APP_DIR / path).resolve()
    return str(path)


@app.get("/health")
def health() -> dict[str, Any]:
    return {
        "status": "ok",
        "ffmpeg_available": shutil.which("ffmpeg") is not None,
        "manim_available": importlib.util.find_spec("manim") is not None,
        "latex_available": shutil.which("latex") is not None,
        "dvisvgm_available": shutil.which("dvisvgm") is not None,
        "reference_wav_exists": Path(DEFAULT_REFERENCE_WAV).exists(),
        "audio_backend_exists": Path(DEFAULT_AUDIO_BACKEND_DIR).exists(),
    }


@app.get("/info")
def info() -> dict[str, Any]:
    return {
        "service": "video_generation",
        "endpoints": ["GET /health", "GET /info", "POST /video", "POST /slides/from-text-services"],
        "default_output_dir": str(DEFAULT_OUTPUT_DIR),
        "default_model_cache": DEFAULT_MODEL_CACHE,
        "default_reference_wav": DEFAULT_REFERENCE_WAV,
        "default_audio_backend_dir": DEFAULT_AUDIO_BACKEND_DIR,
        "supported_tts_backends": ["ali_chatterbox_dahih_lora", "namaa_dahih_lora", "namaa", "habibi"],
        "supported_layouts": ["section_break", "title_only", "title_bullets", "concept", "equation", "code"],
    }


@app.post("/slides/from-text-services")
def slides_from_text_services(req: TextServicesConvertRequest) -> dict[str, Any]:
    run_id = _run_id()
    base_dir = DEFAULT_OUTPUT_DIR / f"convert_{run_id}"
    base_dir.mkdir(parents=True, exist_ok=True)
    input_path = base_dir / "text_services_payload.json"
    input_path.write_text(json.dumps(req.payload, ensure_ascii=False, indent=2), encoding="utf-8")

    try:
        slides = convert_text_services_file(
            input_path,
            endpoint=req.llm_endpoint,
            topic_title=req.topic_title,
            mode=req.mode,
            max_slides=req.max_slides,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    output_path = base_dir / "slides.json"
    output_path.write_text(json.dumps(slides, ensure_ascii=False, indent=2), encoding="utf-8")
    return {"run_id": run_id, "slides": slides, "slides_path": str(output_path)}


@app.post("/video")
def generate_video(req: VideoRequest):
    if req.slides is None and not (req.markdown and req.markdown.strip()):
        raise HTTPException(status_code=400, detail="Provide either slides or markdown.")

    run_id = _run_id()
    base_dir, output_path = _service_paths(run_id, req.output_name)
    request_path = base_dir / "request.json"
    request_path.write_text(req.model_dump_json(indent=2), encoding="utf-8")

    pipeline = VideoPipeline(
        pipeline_cfg=PipelineConfig(
            base_dir=str(base_dir),
            skip_existing=not req.no_cache,
        ),
        renderer_cfg=RendererConfig(
            output_dir=str(base_dir / "scenes"),
            quality=req.quality,
        ),
        tts_cfg=TTSConfig(
            backend=req.tts_backend,
            output_dir=str(base_dir / "audio"),
            ref_audio_path=_reference_path(req),
            ref_audio_text=req.ref_text,
            device=req.device or os.getenv("VIDEO_DEVICE", ""),
            audio_gen_dir=DEFAULT_AUDIO_BACKEND_DIR,
            model_cache_dir=_model_cache_path(req),
            namaa_lora_hf_token=os.getenv("HF_TOKEN", ""),
            generation_preset=req.tts_generation_preset,
            max_chunk_chars=req.tts_max_chars,
            min_chunk_chars=req.tts_min_chars,
            retries=req.tts_retries,
            max_duration_guard=req.tts_max_duration_guard,
        ),
        compositor_cfg=CompositorConfig(
            output_path=str(output_path),
            temp_dir=str(base_dir / "output" / "tmp"),
            transition=req.transition,
        ),
    )

    try:
        if req.preview is not None:
            slides = req.slides
            if slides is None:
                raise HTTPException(status_code=400, detail="preview requires structured slides.")
            if req.preview < 0 or req.preview >= len(slides):
                raise HTTPException(status_code=400, detail=f"preview index out of range for {len(slides)} slides.")
            final_path = pipeline.preview_slide(slides[req.preview], idx=req.preview)
        elif req.slides is not None:
            final_path = pipeline.run(slides=req.slides)
        else:
            final_path = pipeline.run(markdown=req.markdown)
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    response_path = Path(final_path)
    return FileResponse(
        response_path,
        media_type="video/mp4",
        filename=response_path.name,
        headers={
            "X-Video-Run-ID": run_id,
            "X-Video-Output-Path": str(response_path),
        },
    )

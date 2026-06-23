"""
video_compositor.py
-------------------
Merges silent Manim-rendered MP4s with TTS WAV audio into a final video.

Strategy (Option B from design discussion):
    - One audio file per slide  →  slide holds for exactly that audio duration
    - No word-level sync needed (that's Phase 2 with forced alignment)
    - Uses FFmpeg for all A/V operations (no Python video lib dependency)

Pipeline per slide:
    1. Extend silent MP4 to match audio duration
       (freeze last frame if animation is shorter than TTS audio,
        or trim if animation is longer)
    2. Mux extended video + WAV audio → per-slide MP4
    3. Concatenate all per-slide MP4s → final MP4

Transitions:
    "none"     — hard cut between slides
    "fade"     — 0.5s crossfade (requires re-encoding)

Output:
    Single MP4 at cfg.output_path
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------

@dataclass
class CompositorConfig:
    output_path: str = "output/final_video.mp4"
    temp_dir: str = "output/tmp"

    # Video
    resolution: str = "1280x720"        # matches medium_quality Manim output
    fps: int = 30
    video_codec: str = "libx264"
    crf: int = 23                        # quality: lower = better (18-28 range)
    preset: str = "medium"              # encoding speed/compression tradeoff

    # Audio
    audio_codec: str = "aac"
    audio_bitrate: str = "192k"
    sample_rate: int = 24000

    # Transitions
    transition: Literal["none", "fade"] = "none"
    fade_duration: float = 0.5          # seconds, only used when transition="fade"

    # Padding
    # Extra silence added at end of each slide's audio (breathing room)
    end_padding: float = 0.4            # seconds


DEFAULT_COMPOSITOR_CONFIG = CompositorConfig()


# ---------------------------------------------------------------------------
# FFmpeg helpers
# ---------------------------------------------------------------------------

def _run_ffmpeg(args: list[str], label: str = "") -> None:
    """Run an FFmpeg command, raise RuntimeError on failure."""
    cmd = ["ffmpeg", "-y", "-loglevel", "error"] + args
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"FFmpeg failed{f' [{label}]' if label else ''}:\n"
            f"CMD: {' '.join(cmd)}\n"
            f"STDERR: {result.stderr}"
        )


def _get_duration(path: Path) -> float:
    """Return media duration in seconds via ffprobe."""
    cmd = [
        "ffprobe", "-v", "error",
        "-show_entries", "format=duration",
        "-of", "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {path}:\n{result.stderr}")
    data = json.loads(result.stdout)
    return float(data["format"]["duration"])


def _get_video_duration(path: Path) -> float:
    return _get_duration(path)


# ---------------------------------------------------------------------------
# Per-slide: extend/trim video to match audio duration
# ---------------------------------------------------------------------------

def _fit_video_to_audio(
    video_path: Path,
    audio_path: Path,
    target_duration: float,
    output_path: Path,
    cfg: CompositorConfig,
) -> None:
    """
    Make video exactly `target_duration` seconds long:
    - If video is shorter: freeze the last frame to fill the gap.
    - If video is longer: trim to target_duration.
    Then mux with audio.
    """
    video_dur = _get_video_duration(video_path)
    target    = target_duration + cfg.end_padding

    if video_dur < target:
        # Freeze last frame for (target - video_dur) seconds
        freeze_dur = target - video_dur
        _run_ffmpeg([
            "-i", str(video_path),
            "-i", str(audio_path),
            "-filter_complex",
            (
                f"[0:v]tpad=stop_mode=clone:stop_duration={freeze_dur:.4f}[vpad];"
                f"[1:a]apad=pad_dur={cfg.end_padding:.4f}[apad]"
            ),
            "-map", "[vpad]",
            "-map", "[apad]",
            "-c:v", cfg.video_codec,
            "-crf", str(cfg.crf),
            "-preset", cfg.preset,
            "-c:a", cfg.audio_codec,
            "-b:a", cfg.audio_bitrate,
            "-ar", str(cfg.sample_rate),
            "-t", f"{target:.4f}",
            str(output_path),
        ], label=f"fit-freeze {output_path.name}")

    else:
        # Trim video + pad audio end
        _run_ffmpeg([
            "-i", str(video_path),
            "-i", str(audio_path),
            "-filter_complex",
            f"[1:a]apad=pad_dur={cfg.end_padding:.4f}[apad]",
            "-map", "0:v",
            "-map", "[apad]",
            "-c:v", cfg.video_codec,
            "-crf", str(cfg.crf),
            "-preset", cfg.preset,
            "-c:a", cfg.audio_codec,
            "-b:a", cfg.audio_bitrate,
            "-ar", str(cfg.sample_rate),
            "-t", f"{target:.4f}",
            str(output_path),
        ], label=f"fit-trim {output_path.name}")


# ---------------------------------------------------------------------------
# Crossfade transition (optional)
# ---------------------------------------------------------------------------

def _apply_crossfade(
    clip_a: Path,
    clip_b: Path,
    output_path: Path,
    fade_dur: float,
    cfg: CompositorConfig,
) -> None:
    """
    Crossfade the end of clip_a into the start of clip_b.
    Both clips must already have audio.
    """
    dur_a = _get_video_duration(clip_a)
    offset = max(0.0, dur_a - fade_dur)

    _run_ffmpeg([
        "-i", str(clip_a),
        "-i", str(clip_b),
        "-filter_complex",
        (
            f"[0:v][1:v]xfade=transition=fade:duration={fade_dur:.3f}"
            f":offset={offset:.3f}[vx];"
            f"[0:a][1:a]acrossfade=d={fade_dur:.3f}[ax]"
        ),
        "-map", "[vx]",
        "-map", "[ax]",
        "-c:v", cfg.video_codec,
        "-crf", str(cfg.crf),
        "-preset", cfg.preset,
        "-c:a", cfg.audio_codec,
        "-b:a", cfg.audio_bitrate,
        str(output_path),
    ], label=f"crossfade → {output_path.name}")


# ---------------------------------------------------------------------------
# Concatenation
# ---------------------------------------------------------------------------

def _concat_clips(clip_paths: list[Path], output_path: Path, cfg: CompositorConfig) -> None:
    """
    Hard-cut concatenation of MP4 clips via FFmpeg concat demuxer.
    Fastest method, no re-encode.
    """
    # Write concat list file
    list_path = output_path.parent / "concat_list.txt"
    with open(list_path, "w", encoding="utf-8") as f:
        for p in clip_paths:
            f.write(f"file '{p.resolve()}'\n")

    _run_ffmpeg([
        "-f", "concat",
        "-safe", "0",
        "-i", str(list_path),
        "-c", "copy",
        str(output_path),
    ], label="concat-final")

    list_path.unlink(missing_ok=True)


def _concat_clips_with_fade(
    clip_paths: list[Path],
    output_path: Path,
    cfg: CompositorConfig,
) -> None:
    """
    Crossfade concatenation. Re-encodes, slower but smoother.
    Processes clips pairwise left-to-right.
    """
    tmp_dir = Path(cfg.temp_dir) / "fade_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    current = clip_paths[0]

    for i, next_clip in enumerate(clip_paths[1:], start=1):
        merged = tmp_dir / f"merged_{i:03d}.mp4"
        _apply_crossfade(current, next_clip, merged, cfg.fade_duration, cfg)
        current = merged

    # Copy final merged clip to output_path
    import shutil
    shutil.copy2(str(current), str(output_path))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def compose_video(
    video_paths: list[Path],
    audio_results: list,          # list[TTSResult] from tts_engine
    cfg: CompositorConfig = DEFAULT_COMPOSITOR_CONFIG,
) -> Path:
    """
    Compose a final video from per-slide silent MP4s and TTS audio.

    Args:
        video_paths:    Ordered list of silent MP4 paths (from slide_renderer).
        audio_results:  Ordered list of TTSResult objects (from tts_engine).
        cfg:            CompositorConfig.

    Returns:
        Path to the final composed MP4.
    """
    assert len(video_paths) == len(audio_results), (
        f"Mismatch: {len(video_paths)} video clips vs {len(audio_results)} audio files"
    )

    output_path = Path(cfg.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(cfg.temp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    composed_clips: list[Path] = []

    print(f"[compositor] Composing {len(video_paths)} slides …")

    for idx, (video_path, audio_result) in enumerate(zip(video_paths, audio_results)):
        clip_out = tmp_dir / f"composed_{idx:03d}.mp4"

        print(
            f"[compositor] {idx:03d} — "
            f"video={video_path.name}  audio={audio_result.audio_path.name}  "
            f"duration={audio_result.duration:.1f}s"
        )

        _fit_video_to_audio(
            video_path=video_path,
            audio_path=audio_result.audio_path,
            target_duration=audio_result.duration,
            output_path=clip_out,
            cfg=cfg,
        )
        composed_clips.append(clip_out)

    # ── Concatenate all composed clips ─────────────────────────────────────
    print(f"[compositor] Concatenating {len(composed_clips)} clips …")

    if cfg.transition == "fade":
        _concat_clips_with_fade(composed_clips, output_path, cfg)
    else:
        _concat_clips(composed_clips, output_path, cfg)

    final_dur = _get_video_duration(output_path)
    print(f"[compositor] ✓ Final video: {output_path}  ({final_dur:.1f}s total)")

    return output_path


def compose_single_slide(
    video_path: Path,
    audio_path: Path,
    audio_duration: float,
    output_path: Path,
    cfg: CompositorConfig = DEFAULT_COMPOSITOR_CONFIG,
) -> Path:
    """
    Compose a single slide's video + audio. Useful for previewing one slide
    without running the full pipeline.
    """
    output_path.parent.mkdir(parents=True, exist_ok=True)
    _fit_video_to_audio(video_path, audio_path, audio_duration, output_path, cfg)
    return output_path

# Video Generation Inputs and Outputs

This document is the pipeline contract for `video_generation`.

## Service Endpoints

```text
GET  /health
GET  /info
POST /slides/from-text-services
POST /video
```

Local default URL:

```text
http://localhost:8003
```

## POST /video Input

`POST /video` accepts either structured `slides` or a `markdown` string.
Structured slides are preferred for pipeline integration.

```json
{
  "slides": [
    {
      "title": "Degree Centrality",
      "layout": "title_bullets",
      "bullets": ["Direct connection count", "Simple local importance"],
      "concepts": [],
      "narration": "Egyptian Arabic narration with English technical terms.",
      "equation": null,
      "code": null,
      "code_language": "python"
    }
  ],
  "output_name": "lecture_video.mp4",
  "quality": "medium_quality",
  "transition": "fade",
  "no_cache": true,
  "tts_backend": "ali_chatterbox_dahih_lora",
  "tts_generation_preset": "conservative",
  "tts_max_chars": 320,
  "tts_min_chars": 100
}
```

Required:

- `slides` or `markdown`
- For each slide: `title`

Recommended slide fields:

- `layout`: one of `section_break`, `title_only`, `title_bullets`, `concept`, `equation`, `code`
- `bullets`: visual bullet anchors shown on screen
- `concepts`: visual concept terms for concept slides
- `narration`: the only text read by TTS
- `equation`: LaTeX string for equation slides, otherwise `null`
- `code`: code string for code slides, otherwise `null`
- `code_language`: defaults to `python`

Important TTS rule:

```text
narration, transcript, or voiceover is spoken.
bullets and concepts are visual only.
```

## POST /video Output

The response body is the generated MP4 file:

```text
Content-Type: video/mp4
```

Useful response headers:

```text
X-Video-Run-ID: 20260627T184500Z
X-Video-Output-Path: outputs/20260627T184500Z/output/lecture_video.mp4
```

The service also writes run artifacts under:

```text
outputs/<run-id>/
+-- request.json
+-- scenes/
+-- audio/
|   +-- slide_000.wav
|   +-- slide_000.tts_manifest.json
+-- output/
    +-- lecture_video.mp4
    +-- tmp/
```

## POST /slides/from-text-services Input

Use this adapter endpoint when the upstream pipeline has `text_services`
responses but not final video slide JSON yet.

```json
{
  "topic_title": "Social Network Analysis",
  "mode": "medium",
  "max_slides": 12,
  "llm_endpoint": "",
  "payload": {
    "api_explain_response": {"explanation": "..."},
    "api_tts_script_response": {"friendly_script": "..."},
    "api_translate_to_arabic_tts_response": {"arabic_script": "..."}
  }
}
```

Accepted payload shapes include:

- `{"explanation": "..."}`
- `{"friendly_script": "...", "ssml_format": "..."}`
- `{"arabic_script": "...", "ssml_format": "..."}`
- combined bundles containing those fields
- existing `{"slides": [...]}` wrappers
- raw slide arrays when using the CLI adapter directly

If `llm_endpoint` is empty, the adapter uses deterministic fallback
structuring. If it is set, the adapter posts to the given GPT-OSS-compatible
slide-structuring endpoint.

## POST /slides/from-text-services Output

```json
{
  "run_id": "20260627T184500Z",
  "slides": [
    {
      "title": "Social Network Analysis",
      "layout": "section_break",
      "bullets": [],
      "concepts": [],
      "narration": "...",
      "equation": null,
      "code": null,
      "code_language": "python"
    }
  ],
  "slides_path": "outputs/convert_20260627T184500Z/slides.json"
}
```

## CLI Inputs

The CLI supports the same core inputs:

```powershell
python .\video_pipeline.py --json .\tests\fixtures\01_short_ml_basics.json --output .\outputs\sample.mp4
python .\video_pipeline.py --markdown .\lecture.md --output .\outputs\lecture.mp4
Get-Content .\slides.json | python .\video_pipeline.py --slides-stdin --output .\outputs\lecture.mp4
```

## CLI Outputs

```text
Final video: path passed to --output
Rendered scenes: <base-dir>/scenes
TTS audio: <base-dir>/audio
TTS manifests: <base-dir>/audio/slide_XXX.tts_manifest.json
Temporary composition files: <base-dir>/output/tmp
```

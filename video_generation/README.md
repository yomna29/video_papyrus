# Video Generation Service

This folder contains the Manim-based video generation service used by the
Papyrus pipeline. It mirrors the deployable style of `tts_service2`: service
entrypoint, local run script, committed conda environment files, ignored runtime
outputs, model cache configuration, and explicit API documentation.

The service API is:

```text
GET  /health
GET  /info
POST /slides/from-text-services
POST /video
```

`POST /video` returns MP4 bytes. See `README_INPUT_OUTPUTS.md` for the full contract.

## What It Does

```text
structured slide JSON or markdown
  -> Manim silent scenes
  -> Egyptian Arabic TTS per slide
  -> FFmpeg composition
  -> final MP4
```

Default runtime choices:

- Renderer: `slide_renderer.py` using Manim.
- TTS backend: `ali_chatterbox_dahih_lora`.
- Voice reference: `reference.wav`.
- Model cache: `models_cache/namaa_dahih_lora_hf`.
- TTS preset: `conservative`.
- Stable chunking: `--tts-max-chars 320 --tts-min-chars 100`.

## Folder Structure

```text
video_generation/
+-- app.py
+-- video_pipeline.py
+-- slide_renderer.py
+-- tts_engine.py
+-- video_compositor.py
+-- document_to_video_json.py
+-- text_services_to_video_json_groq.py
+-- audio_backend/
|   +-- generate_narration.py
|   +-- generate_narration_namaa_dahih_lora.py
+-- tests/fixtures/
+-- outputs/.gitkeep
+-- models_cache/.gitkeep
+-- reference.wav
+-- environment.yml
+-- requirements.lock.txt
+-- .env
+-- requirements.txt
+-- run_local.ps1
+-- README_INPUT_OUTPUTS.md
```

Do not commit generated videos, rendered scenes, audio chunks, model weights,
or real token values. `.gitignore` already excludes generated artifacts.

## Reproduce `video_env`

The exact exported conda environment is included as:

```text
environment.yml
environment.full.yml
requirements.lock.txt
```

Use `environment.yml` for normal recreation. It is exported from the real
`video_env` with build strings removed and without a machine-specific `prefix`.
`environment.full.yml` keeps conda build strings for debugging if a package
resolver issue appears.

Create the environment:

```powershell
conda env create -f environment.yml
conda activate video_env
```

If the environment already exists:

```powershell
conda env update -n video_env -f environment.yml --prune
conda activate video_env
```

System tools must also be available on `PATH`:

```powershell
ffmpeg -version
latex --version
dvisvgm --version
```

Manim uses LaTeX for equation rendering. Install a TeX distribution such as
MiKTeX on Windows if those checks fail.

## Runtime `.env`

The committed `.env` contains non-secret runtime defaults:

```text
VIDEO_OUTPUT_DIR=./outputs
VIDEO_MODEL_CACHE=./models_cache/namaa_dahih_lora_hf
VIDEO_REFERENCE_WAV=./reference.wav
VIDEO_AUDIO_BACKEND_DIR=./audio_backend
VIDEO_DEVICE=cuda
```

Keep `HF_TOKEN=` and `GROQ_API_KEY=` blank in Git. If a teammate needs private
model access or Groq slide structuring, they should set those values locally in
their shell before running the service.

## Run Locally

From this folder:

```powershell
conda activate video_env
.\run_local.ps1 -PythonPath python -Port 8003 -Device cuda
```

`run_local.ps1` loads `.env` first, then applies any command-line overrides.

Health check:

```powershell
Invoke-RestMethod "http://localhost:8003/health"
```

Generate a video from a fixture:

```powershell
$body = @{
  slides = Get-Content ".\tests\fixtures\01_short_ml_basics.json" -Raw | ConvertFrom-Json
  output_name = "01_short_ml_basics.mp4"
  quality = "medium_quality"
  no_cache = $true
} | ConvertTo-Json -Depth 20

Invoke-WebRequest `
  -Uri "http://localhost:8003/video" `
  -Method Post `
  -ContentType "application/json; charset=utf-8" `
  -Body $body `
  -OutFile ".\outputs\01_short_ml_basics.mp4"
```

## CLI Usage

Run from this folder:

```powershell
conda activate video_env
$env:PYTHONIOENCODING = "utf-8"

python ".\video_pipeline.py" `
  --json ".\tests\fixtures\01_short_ml_basics.json" `
  --base-dir ".\outputs\01_short_ml_basics_run" `
  --output ".\outputs\01_short_ml_basics.mp4" `
  --ref-audio ".\reference.wav" `
  --tts-model-cache-dir ".\models_cache\namaa_dahih_lora_hf" `
  --no-cache `
  --tts-generation-preset conservative `
  --tts-max-chars 320 `
  --tts-min-chars 100
```

Preview one slide:

```powershell
python ".\video_pipeline.py" `
  --json ".\tests\fixtures\01_short_ml_basics.json" `
  --preview 1 `
  --base-dir ".\outputs\preview_slide_1" `
  --ref-audio ".\reference.wav" `
  --tts-model-cache-dir ".\models_cache\namaa_dahih_lora_hf" `
  --no-cache
```

## Text Services Adapter

Convert a `text_services` bundle into video slide JSON:

```powershell
python ".\document_to_video_json.py" `
  --input ".\tests\fixtures\lecture8_text_services_mock_outputs.json" `
  --output ".\outputs\lecture8_slides.json" `
  --topic-title "Social Network Analysis" `
  --mode detailed
```

Optional Groq-backed GPT-OSS route:

```powershell
$env:GROQ_API_KEY = "..."

python ".\text_services_to_video_json_groq.py" `
  --input ".\tests\fixtures\lecture8_text_services_mock_outputs.json" `
  --output ".\outputs\lecture8_groq_slides.json" `
  --topic-title "Social Network Analysis" `
  --mode detailed
```

Then pass the generated JSON to `video_pipeline.py` or `POST /video`.

## Tests

Offline checks that do not generate full video/audio:

```powershell
python ".\test_pipeline.py"
python -m py_compile `
  ".\app.py" `
  ".\video_pipeline.py" `
  ".\tts_engine.py" `
  ".\slide_renderer.py" `
  ".\video_compositor.py" `
  ".\document_to_video_json.py" `
  ".\text_services_to_video_json_groq.py"
```

## Push As A Standalone Repo

From the parent project:

```powershell
cd .\video_generation
git init
git add .
git commit -m "Add video generation service"
git branch -M main
git remote add origin <repo-url>
git push -u origin main
```

Large local artifacts are ignored by default. Check before pushing:

```powershell
git status --short
```

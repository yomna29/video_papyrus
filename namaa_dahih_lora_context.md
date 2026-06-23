# NAMAA Dahih LoRA Fine-Tuning Context

Use this with `namaa_dahih_lora_colab.py`.

## Main Script

File:

```text
namaa_dahih_lora_colab.py
```

Notebook version:

```text
namaa_dahih_lora_colab.ipynb
```

Purpose:

- Colab-ready LoRA fine-tuning script for NAMAA Egyptian Arabic TTS.
- Base model: `NAMAA-Space/NAMAA-Egyptian-TTS`.
- Dataset: `YomnaGharib/dahih-tts2-demucs-cleaned`.
- Output adapter repo: `YomnaGharib/namaa-dahih-egyptian-lora`.
- Fine-tunes LoRA adapters on the Chatterbox multilingual `T3` module.
- Keeps `S3Gen` and voice encoder frozen.
- Caches discrete speech tokens before training.
- Splits train/validation by episode to reduce leakage.
- Saves checkpoints to Hugging Face under both `checkpoints/step-*` and `latest`.
- Uploads a standalone `inference_snippet.py` after training.

## Expected Environment

The script is intended for Google Colab with a CUDA GPU runtime.

It installs:

```text
torch==2.6.0
torchaudio==2.6.0
chatterbox-tts==0.1.3
datasets[audio]
accelerate
peft
huggingface_hub
safetensors
soundfile
librosa
pandas
tqdm
jiwer
tensorboard
```

The script logs into Hugging Face using either:

- `HF_TOKEN` from Colab userdata, or
- `HF_TOKEN` from environment variables, or
- interactive `huggingface_hub.login()`.

## Important Config Values

Defined near the top of `namaa_dahih_lora_colab.py`:

```python
BASE_MODEL_REPO_ID = "NAMAA-Space/NAMAA-Egyptian-TTS"
DATASET_REPO_ID = "YomnaGharib/dahih-tts2-demucs-cleaned"
OUTPUT_MODEL_REPO_ID = "YomnaGharib/namaa-dahih-egyptian-lora"

MANIFEST_GLOBS = [
    "**/dahih_train_vertex.jsonl",
    "**/dahih_val_vertex.jsonl",
]

WORK_DIR = Path("/content/namaa_dahih_lora")
LANGUAGE_ID = "ar"
SEED = 1337
VAL_EPISODE_FRACTION = 0.08

MIN_DURATION_SEC = 2.0
MAX_DURATION_SEC = 18.5
MAX_TEXT_CHARS = 420

BATCH_SIZE = 1
GRAD_ACCUM_STEPS = 16
MAX_TRAIN_STEPS = 6000
LEARNING_RATE = 1e-4
WARMUP_STEPS = 200
WEIGHT_DECAY = 0.01
TEXT_LOSS_WEIGHT = 0.05
MAX_GRAD_NORM = 1.0
SAVE_EVERY_STEPS = 500
EVAL_EVERY_STEPS = 500

LORA_R = 16
LORA_ALPHA = 32
LORA_DROPOUT = 0.05
LORA_TARGET_MODULES = [
    "q_proj", "k_proj", "v_proj", "o_proj",
    "gate_proj", "up_proj", "down_proj",
]
```

## Dataset Expectations

The dataset repo should contain audio files and fixed JSONL manifests.

The script searches for:

```text
**/dahih_train_vertex.jsonl
**/dahih_val_vertex.jsonl
```

Each row should include enough information to resolve:

- audio path or file reference
- text/transcript
- duration, or enough audio metadata to compute/filter duration
- episode identity, so validation can split by episode

The script filters rows by:

- duration between `MIN_DURATION_SEC` and `MAX_DURATION_SEC`
- text length under `MAX_TEXT_CHARS`
- existing/resolvable audio path

## Training Flow

High-level script sections:

1. Install dependencies.
2. Configure repos, paths, training hyperparameters, and LoRA settings.
3. Login to Hugging Face and check CUDA.
4. Normalize Arabic text.
5. Download dataset snapshot and load manifests.
6. Resolve audio paths.
7. Split train/validation by episode.
8. Download and load NAMAA base checkpoint.
9. Choose a reference clip and prepare model conditionals.
10. Convert text/audio to T3 token training examples.
11. Cache speech tokens.
12. Create PyTorch dataset/dataloaders.
13. Apply PEFT LoRA to `model.t3`.
14. Train with gradient accumulation and mixed precision.
15. Evaluate periodically.
16. Save/upload checkpoints and final adapter.
17. Generate validation samples.
18. Upload standalone inference snippet.
19. Provide long-form video narration stitching helper.

## Inference After Training

The generated adapter is expected at:

```text
YomnaGharib/namaa-dahih-egyptian-lora/latest
```

The script writes and uploads:

```text
inference_snippet.py
```

That snippet:

- loads `NAMAA-Space/NAMAA-Egyptian-TTS`
- loads the T3 base checkpoint `t3_mtl23ls_v2.safetensors`
- wraps `model.t3` with `PeftModel.from_pretrained(...)`
- generates Arabic speech using a reference audio prompt

## Current Local Video Generation Context

The local video generation pipeline was updated to use the `audio_gen` Namaa backend by default.

Relevant files:

```text
video generation/tts_engine.py
video generation/video_pipeline.py
audio_gen/generate_narration.py
```

Current video TTS behavior:

- `TTSConfig.backend` defaults to `"namaa"`.
- `TTSConfig.namaa_finetuned` defaults to `True`.
- This uses:

```text
AliAbdallah/egyptian-arabic-tts-chatterbox
model.safetensors
```

through:

```text
audio_gen/generate_narration.py
```

Single-slide preview command:

```powershell
.\audio_gen\Namaa_tts\Scripts\python.exe ".\video generation\test.py"
```

Preview from `slides.json`:

```powershell
.\audio_gen\Namaa_tts\Scripts\python.exe ".\video generation\video_pipeline.py" --json slides.json --preview 0 --tts-backend namaa --namaa-finetuned --no-cache
```

Arabic slide text rendering was also fixed to use:

```text
Noto_Naskh_Arabic/static/NotoNaskhArabic-Regular.ttf
```

inside:

```text
video generation/slide_renderer.py
```

## Pending Slides Generator Context

The next planned task is to build a slide generator that uses `gpt-oss-20b` to convert a transcript JSON into the `slides.json` format consumed by the video pipeline.

Questions already identified before implementation:

1. What is the exact input transcript JSON shape?
2. Should output exactly match the current `slides.json` schema?
3. How should slide count be decided?
4. Should narration be copied, cleaned, summarized, or rewritten in Egyptian Arabic?
5. Should on-screen text be Egyptian Arabic, MSA, English, or mixed?
6. Should layouts be limited to existing values: `section_break`, `title_only`, `title_bullets`, `concept`, `equation`, `code`?
7. Should equations/code be detected automatically?
8. How is `gpt-oss-20b` accessed: HTTP endpoint, Ollama, vLLM, LM Studio, or Python library?
9. Where should the generator live: `video generation/slides_generator.py` or elsewhere?
10. Should `video_pipeline.py` automatically run transcript JSON -> slides JSON -> video?
11. How should long transcripts be chunked?
12. Should intermediate files be saved?
13. Should invalid GPT JSON be retried/repaired?
14. What slide style constraints should be enforced?
15. Are there existing transcript JSON and ideal `slides.json` examples to match?


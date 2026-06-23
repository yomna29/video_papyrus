---
license: apache-2.0
language:
  - ar
tags:
  - text-to-speech
  - egyptian-arabic
  - chatterbox
  - namaa
  - lora
base_model:
  - NAMAA-Space/NAMAA-Egyptian-TTS
  - AliAbdallah/egyptian-arabic-tts-chatterbox
datasets:
  - YomnaGharib/dahih-tts2-demucs-cleaned
---

# NAMAA Dahih Egyptian LoRA

This repository contains LoRA adapters for a NAMAA/Chatterbox Egyptian Arabic TTS checkpoint. The run starts from `AliAbdallah/egyptian-arabic-tts-chatterbox` and fine-tunes the Chatterbox multilingual T3 module on demucs-cleaned Dahih speech from `YomnaGharib/dahih-tts2-demucs-cleaned`.

The goal is to improve Egyptian Arabic robustness, pronunciation, and long-form narration behavior while keeping the acoustic decoder and voice encoder frozen.

## Training Data

Default training data:

- Dataset: `YomnaGharib/dahih-tts2-demucs-cleaned`
- Speaker label: `dahih`
- Language: `ar`
- Audio cleanup: music and background noise were removed with Demucs-style cleaning before fine-tuning.
- Manifest cleanup: old GCS paths are resolved against the Hugging Face archive layout, missing audio rows are reported, and train/validation are rebuilt as episode-disjoint splits.

The Colab workflow downloads `archives/*.zip` and `manifests/*`, extracts each episode archive, resolves segment paths such as `dahih1/dahih1_seg_0001.wav`, and writes cleaned manifests under `manifests/`.

## Text Normalization

Training text is normalized to better match generation-time input:

- Arabic diacritics and Quranic marks are removed.
- Tatweel is removed.
- Alef forms are normalized to `ا`.
- `ى` is normalized to `ي`.
- `ة` is normalized to `ه`.
- `ؤ` and `ئ` are normalized to `و` and `ي`.
- Arabic and Persian digits are converted, then numbers are verbalized in Egyptian Arabic.
- Punctuation, quotes, slashes, backslashes, and most symbols are removed.
- Arabic words, English words, and spaces are retained.

## Repository Layout

Expected uploaded artifacts:

```text
latest/
checkpoints/step-*/
final/
manifests/dahih_train_cleaned.jsonl
manifests/dahih_val_cleaned.jsonl
reports/manifest_summary.json
reports/missing_audio_report.jsonl
reports/filtered_rows_report.jsonl
```

`latest/` is updated whenever a checkpoint is pushed so inference scripts can always target the newest adapter.

## Inference

Use the companion local script:

```bash
python audio_gen/generate_narration_namaa_dahih_lora.py \
  --input audio_gen/input.json \
  --reference audio_gen/reference.wav \
  --adapter-repo YomnaGharib/namaa-dahih-egyptian-lora \
  --adapter-subfolder latest
```

The loader applies:

1. `NAMAA-Space/NAMAA-Egyptian-TTS`
2. `AliAbdallah/egyptian-arabic-tts-chatterbox`
3. this LoRA adapter

## License

Apache 2.0.

Check the upstream model and dataset pages for their own license and attribution requirements before redistribution or commercial use.

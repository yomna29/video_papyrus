# Audio Generation Cleaner

This folder contains one local script for cleaning a JSON transcript, generating narration chunks, retrying failed chunks, and stitching a final WAV.

Script:

```text
generate_narration.py
```

Input JSON must be one object:

```json
{
  "transcript_text": "أعزائي المشاهدين... [pause] نكمل..."
}
```

Put your reference audio here unless you pass another path:

```text
audio_gen/reference.wav
```

## Run With NAMAA

Use the `Namaa_tts` environment:

```powershell
cd "C:\Users\yyomn\OneDrive\Documents\Final Term\grad\test_eg_ar"
.\Namaa_tts\Scripts\python.exe .\audio_gen\generate_narration.py --input .\audio_gen\input.json --engine namaa
```

## Run With EGTTS v0.2 / XTTS

Use your working XTTS/Coqui environment. The script downloads `YomnaGharib/Egtts-v0.2` into `audio_gen\models_cache\egtts-v0.2` and skips files already present.

```powershell
python .\audio_gen\generate_narration.py --input .\audio_gen\input.json --engine xtts
```

The default XTTS checkpoint is:

```text
checkpoint_71500.pth
```

## Outputs

Each run creates:

```text
audio_gen/outputs/generated_YYYY-MM-DD_HHMMSS/
├── final.wav
├── chunks.csv
├── cleaned_events.json
├── failed_chunks.json
└── chunks/
```

## Important Arguments

General:

```text
--input PATH                  JSON input file. Required.
--field transcript_text        JSON field to read.
--engine namaa|xtts            TTS backend. Default: namaa.
--output-dir PATH              Output parent folder.
--run-name NAME                Custom run folder name.
--reference PATH               Speaker reference wav. Default: audio_gen/reference.wav.
--model-cache PATH             Model cache. Default: audio_gen/models_cache.
--device cuda|cpu              Device. Empty means auto.
--clean-only                   Only write cleaned_events.json, no audio generation.
```

Cleaning and splitting:

```text
--punctuation-mode pause|keep|remove
                              Default: pause. Converts punctuation into silence markers.
--pause-ms 200                 Silence for [pause].
--transition-ms 400            Silence for [transition].
--comma-pause-ms 120           Silence for commas/semicolons when punctuation-mode=pause.
--stop-pause-ms 240            Silence for dots/questions/exclamation when punctuation-mode=pause.
--max-chars 150                Max speech chunk length before splitting.
--keep-parentheses             Keep parenthesized text. Default removes it.
--keep-diacritics              Keep tashkeel. Default removes it.
--keep-quotes                  Keep quotation marks. Default removes them.
```

Retries:

```text
--retries 4                    Attempts per chunk before split fallback.
--split-retry-passes 1         If all retries fail, split smaller and retry.
--min-split-chars 55           Smallest fallback chunk size.
--retry-sleep-sec 0.2          Wait between retries.
```

Audio stitching:

```text
--fade-ms 8                    Tiny fade on each chunk to avoid clicks.
--peak-normalize / --no-peak-normalize
                              Light peak normalization for final.wav. Default enabled.
--peak-target 0.95             Peak target when normalization is enabled.
```

XTTS-specific:

```text
--xtts-repo YomnaGharib/Egtts-v0.2
--xtts-checkpoint checkpoint_71500.pth
--xtts-gpt-cond-len 3
```

## Examples

Clean only:

```powershell
.\Namaa_tts\Scripts\python.exe .\audio_gen\generate_narration.py --input .\audio_gen\input.json --clean-only
```

Namaa with shorter chunks and more retries:

```powershell
.\Namaa_tts\Scripts\python.exe .\audio_gen\generate_narration.py --input .\audio_gen\input.json --engine namaa --max-chars 120 --retries 6
```

Namaa with the Egyptian Arabic fine-tuned checkpoint:

```powershell
.\Namaa_tts\Scripts\python.exe .\audio_gen\generate_narration.py --input .\audio_gen\input.json --engine namaa --device cpu --namaa-finetuned
```

Namaa without punctuation pauses:

```powershell
.\Namaa_tts\Scripts\python.exe .\audio_gen\generate_narration.py --input .\audio_gen\input.json --engine namaa --punctuation-mode remove
```

XTTS with a custom run name:

```powershell
python .\audio_gen\generate_narration.py --input .\audio_gen\input.json --engine xtts --run-name transformer_xtts_test
```

## Notes

- `[pause]` and `[transition]` are never sent to the TTS model. They become silence WAV chunks.
- With `--punctuation-mode pause`, commas/semicolons/dots/questions also become silence and are not sent to the model.
- Namaa repetition warnings from Chatterbox are treated as failed attempts, so the chunk is retried with safer sampling settings.
- If all retries fail, the script splits the chunk smaller and retries. Failed chunks are logged but do not stop the full run.
- Numbers, years, decimals, percentages, and common power notation are converted before generation. Examples: `2014`, `28.4`, `36 مليون`, `10^-9`, `10⁻⁹`.

# Text Services Output Formats

This file documents the current outputs from:

`ai-tutor-main/ai-tutor-main/Backend/text_services/main.py`

The clean video-generation boundary should be after `text_services`, not after
raw document extraction. The video generator can keep accepting a raw slide
array for now.

## Recommended Video Source Candidates

1. `arabic_script` from `/api/translate-to-arabic-tts`
   - Best source for per-slide `narration`.
   - Already Egyptian Arabic with English technical terms.
   - Contains `[pause]` and `[transition]` tokens that can guide slide cuts.

2. `explanation` from `/api/explain`
   - Best source for educational structure.
   - English detailed explanation in labeled steps.
   - Useful for deciding slide sections, bullets, concepts, equations, and order.

3. `friendly_script` from `/api/tts-script`
   - Best source for tone and spoken flow before Arabic translation.
   - Useful if the Arabic script is missing or needs re-generation.

For video generation, I recommend a combined intermediate object:

```json
{
  "mode": "short | medium | detailed",
  "explanation": "...",
  "friendly_script": "...",
  "arabic_script": "..."
}
```

Then GPT-OSS converts that object into the final slide array consumed by
`video_pipeline.py`.

## `/api/explain`

Input model:

```json
{
  "long_text": "...",
  "qty": "standard",
  "diff": "standard"
}
```

Output:

```json
{
  "explanation": "Step 1 - Outline...\n\nStep 2 - Section-by-section...\n\nStep 3 - Context & Motivation...\n\nStep 4 - Summary..."
}
```

Notes:

- `qty` and `diff` exist on the shared request model but are not used by
  `full_explanation`.
- The returned value is plain text, not JSON inside the string.

## `/api/tts-script`

Input model:

```json
{
  "long_text": "...",
  "qty": "standard",
  "diff": "standard"
}
```

Output:

```json
{
  "friendly_script": "Hello, my dear viewers... [pause] ... [transition] ...",
  "ssml_format": "<speak>\nHello, my dear viewers...<break time=\"200ms\"/>\n</speak>"
}
```

Notes:

- `friendly_script` is English.
- `[pause]` becomes `<break time="200ms"/>`.
- `[transition]` becomes `<break time="600ms"/>`.

## `/api/translate-to-arabic-tts`

Input model:

```json
{
  "long_text": "English script from /api/tts-script",
  "qty": "standard",
  "diff": "standard"
}
```

Output:

```json
{
  "arabic_script": "أعزائي المشاهدين... Social Network Analysis ... [pause] ... [transition] ...",
  "ssml_format": "<speak xml:lang='ar-EG'>\nأعزائي المشاهدين...<break time=\"200ms\"/>\n</speak>"
}
```

Notes:

- This is the primary text for TTS/video narration.
- It should remain fully Egyptian Arabic with English technical terms.

## `/api/summarize`

Input model:

```json
{
  "long_text": "...",
  "qty": "standard",
  "diff": "standard"
}
```

Output:

```json
{
  "summary_html": "<div class='lecture-summary'><h2>...</h2><h3>...</h3><p>...</p><h3>Key Takeaways</h3><ul><li>...</li></ul></div>"
}
```

Notes:

- The function returns a single HTML string.
- The prompt requires one root `<div class='lecture-summary'>`.
- It should not include `<html>`, `<body>`, `<head>`, `<style>`, or scripts.
- Equations should be in `<div class='equation'>\\[ ... \\]</div>`.

## `/api/questions`

Input model:

```json
{
  "long_text": "...",
  "qty": "low | standard | high | numeric string",
  "diff": "standard | hard"
}
```

Output:

```json
{
  "questions": [
    {
      "id": 1,
      "question": "Question text here",
      "options": [
        {"key": "a", "text": "Option A"},
        {"key": "b", "text": "Option B"},
        {"key": "c", "text": "Option C"},
        {"key": "d", "text": "Option D"}
      ],
      "answer": "a",
      "explanation_points": [
        {"key": "a", "text": "Correct: explain why this is right."},
        {"key": "b", "text": "Incorrect: explain why this is wrong."},
        {"key": "c", "text": "Incorrect: explain why this is wrong."},
        {"key": "d", "text": "Incorrect: explain why this is wrong."}
      ]
    }
  ]
}
```

Quantity mapping:

- `low`: 10
- `standard`: 15
- `high`: 30
- numeric string: exact integer

## `/api/flipcards`

Input model:

```json
{
  "long_text": "...",
  "qty": "low | standard | high | numeric string",
  "diff": "standard | hard"
}
```

Output:

```json
{
  "flashcards": [
    {
      "id": 1,
      "front": "Question text here",
      "back": "Concise answer here",
      "clarification": [
        "Why the answer is correct.",
        "Common misunderstanding or incorrect alternative."
      ]
    }
  ]
}
```

Quantity mapping:

- `low`: 10
- `standard`: 15
- `high`: 30
- numeric string: exact integer

## `/health`

Output:

```json
{
  "status": "healthy"
}
```

## Older `Backend/Main.py`

There is also an older FastAPI entrypoint at:

`ai-tutor-main/ai-tutor-main/Backend/Main.py`

It exposes different paths and wrappers:

- `/ocr` returns `true` and writes OCR text into `LessonVectorDB`.
- `/summarize` returns `{"summary": "..."}`
- `/flip-cards` returns a parsed JSON array/list from model output, not the
  same wrapper as `/api/flipcards`.
- `/questions` returns a parsed JSON array/list from model output.
- `/full-explanation` is commented out.

For the video pipeline, use `text_services/main.py` as the contract unless you
explicitly decide to revive the older entrypoint.

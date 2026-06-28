"""
Generate video_generation slide JSON from text_services outputs via Groq GPT-OSS.

Input is the current text_services-style bundle, for example:
  {
    "mode": "detailed",
    "api_explain_response": {"explanation": "..."},
    "api_tts_script_response": {"friendly_script": "..."},
    "api_translate_to_arabic_tts_response": {"arabic_script": "..."}
  }

The model is asked to return {"slides": [...]}; this script writes only the raw
slide array expected by video_pipeline.py.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any

from document_to_video_json import (
    load_text_services_payload,
    validate_and_normalise_slides,
)


MODEL_NAME = "openai/gpt-oss-120b"
GROQ_BASE_URL = "https://api.groq.com/openai/v1"
MAX_RETRIES = 4
DEFAULT_TEMPERATURE = 0.15

MODE_RANGES = {
    "short": (8, 12),
    "medium": (13, 17),
    "detailed": (18, 24),
}

MODE_NARRATION_CHARS = {
    "short": "350-650",
    "medium": "500-900",
    "detailed": "700-1200",
}

MODE_CHARS_PER_SLIDE = {
    "short": 430,
    "medium": 560,
    "detailed": 760,
}

MODE_MAX_TOKENS = {
    "short": 7000,
    "medium": 10000,
    "detailed": 14000,
}

VALID_LAYOUTS = {
    "section_break",
    "title_only",
    "title_bullets",
    "concept",
    "equation",
    "code",
}

MIN_TTS_NARRATION_CHARS = 100


SYSTEM_PROMPT = """\
You are the senior educational slide designer for Papyrus, an Egyptian Arabic
video pipeline.

You receive outputs from text_services:
- Full_Explanation output in English: use it for educational structure and depth.
- ScriptGenerator output in English: use it for tone and ordering only.
- English_To_Arabic_TTS output in Egyptian Arabic: split this into slide narration.

Return ONLY valid JSON. The root object must have exactly one key: "slides".

Schema:
{
  "slides": [
    {
      "title": "string",
      "layout": "section_break | title_only | title_bullets | concept | equation | code",
      "bullets": ["compact English phrase"],
      "concepts": ["English key term"],
      "narration": "Egyptian Arabic narration with English technical terms",
      "equation": "LaTeX string or null",
      "code": "code string or null",
      "code_language": "python"
    }
  ]
}

─── TITLES ──────────────────────────────────────────────────────────────────
- Titles MUST be English for technical, scientific, or academic content.
- Use Arabic in titles ONLY for purely cultural or non-technical phrases.
- Good: "Degree Centrality", "Graph Representation", "PageRank Algorithm"
- Bad: "مقياس المركزية", "الشبكة كـ Graph"

─── BULLETS ─────────────────────────────────────────────────────────────────
- Bullets are the visual anchors displayed on screen while narration plays.
- They must be the best possible concise summary of what the narration explains.
- Think: "what would a student note down while watching this slide?"
- Format: compact English phrases, 3-10 words, noun phrase or short clause.
- Use parallel grammatical structure within a slide.
- Never copy Arabic transcript sentences into bullets.
- Good: "Degree = direct connection count", "In-degree → authority score"
- Bad: "Degree centrality بتعد عدد ال edges المتصلة بال node"
- Use 3-6 bullets per slide. Up to 7 only when genuinely needed.

─── CONCEPT DEFINITIONS ─────────────────────────────────────────────────────
- For concept layout, you may add a short Arabic definition after the English
  term using a pipe separator: "Degree Centrality | عدد الـ edges المباشرة"
- This gives the slide a bilingual term-definition format.
- The definition should be 3-8 Arabic words, not a full sentence.
- Only use the pipe format when a brief Arabic gloss genuinely adds clarity.

─── FIRST SLIDE ─────────────────────────────────────────────────────────────
- The first slide MUST use layout 'title_bullets' or 'concept'.
- It must show real educational content: the topic's core concepts or overview.
- NEVER make the first slide a 'section_break'. Greetings belong in narration.
- The first slide narration should include the Papyrus greeting naturally.

─── NARRATION ───────────────────────────────────────────────────────────────
- Narration is Egyptian Arabic with English technical terms in Latin script.
- Narration should be RICH and THOROUGH. Explain each concept clearly and deeply,
  the way an engaging Arabic educator would speak — think Dahih YouTube style.
- You SHOULD expand beyond the source Arabic script when it improves understanding.
  Use the English explanation as the authoritative guide for depth and accuracy.
- Never truncate narration to be short. If a concept needs 600-1000 chars to
  explain well, use that. If a slide's narration would be too long, split the
  content into two slides instead of compressing the explanation.
- Minimum narration per slide: 150 chars. There is no upper limit per slide.
- Keep [pause] and [transition] tokens from the source when they help pacing.
- The opening greeting ("أعزائي المشاهدين...") belongs in the first slide's narration.

─── LAYOUT RULES ────────────────────────────────────────────────────────────
- 'concept': introduce 2-5 key terms/algorithms with English labels. Best for definitions.
- 'equation': ONLY when the explanation contains a real formula. Never invent formulas.
- 'title_bullets': explanatory content with a list of steps, properties, or comparisons.
- 'code': only for code examples.
- 'section_break': ONLY for a genuinely new major block in a long deck (>15 slides).
  Must have narration >= 250 chars previewing the block. Never use as slide 1.
- 'title_only': avoid entirely.

─── CONTENT QUALITY ─────────────────────────────────────────────────────────
- Every slide must advance understanding, not repeat the previous slide.
- Synthesize compact bullets from the explanation; do not copy transcript sentences.
- A slide's bullets/concepts must match exactly what its narration explains.
- Include the greeting and closing naturally in narration — no standalone slides for them.
- Do not add metadata, markdown fences, explanations, comments, or extra keys.
- Use null for equation/code when absent.
"""


RETRY_PROMPT = """\
Your previous response was invalid for the video slide schema.
Return ONLY valid JSON with this exact root shape:
{"slides":[{"title":"...","layout":"title_bullets","bullets":["..."],"concepts":[],"narration":"...","equation":null,"code":null,"code_language":"python"}]}

No markdown. No commentary. No extra keys.
"""


_INVALID_BACKSLASH_RE = re.compile(r'(?<!\\)\\(?!["\\/bfnrtu])')


def estimate_tokens(text: str) -> int:
    try:
        import tiktoken

        try:
            enc = tiktoken.encoding_for_model("gpt-4")
        except Exception:
            enc = tiktoken.get_encoding("cl100k_base")
        return len(enc.encode(text))
    except Exception:
        return max(1, len(text) // 4)


def _groq_api_key() -> str:
    key = os.getenv("GROQ_API_KEY", "").strip()
    if key:
        return key

    try:
        import dotenv

        dotenv.load_dotenv()
        key = os.getenv("GROQ_API_KEY", "").strip() or (dotenv.get_key(".env", "GROQ_API_KEY") or "").strip()
    except Exception:
        key = ""

    if not key:
        raise RuntimeError("GROQ_API_KEY is not set. Put it in the environment or .env.")
    return key


def _load_client():
    from openai import OpenAI

    return OpenAI(base_url=GROQ_BASE_URL, api_key=_groq_api_key())


def _mode_range(mode: str, max_slides: int | None) -> tuple[int, int]:
    if max_slides is not None:
        return max(1, min(max_slides, max_slides)), max(1, max_slides)
    return MODE_RANGES.get(mode, MODE_RANGES["medium"])


def _source_count_hint(payload: dict[str, Any]) -> int | None:
    raw = payload.get("raw")
    candidates: list[Any] = []
    if isinstance(raw, dict):
        source = raw.get("source")
        if isinstance(source, dict):
            candidates.extend([
                source.get("slide_count"),
                source.get("page_count"),
                source.get("original_slide_count"),
                source.get("original_page_count"),
            ])
        candidates.extend([
            raw.get("slide_count"),
            raw.get("page_count"),
            raw.get("original_slide_count"),
            raw.get("original_page_count"),
        ])
    for value in candidates:
        try:
            count = int(value)
        except (TypeError, ValueError):
            continue
        if count > 0:
            return count
    return None


def infer_slide_count(payload: dict[str, Any], mode: str, max_slides: int | None = None) -> int:
    low, high = _mode_range(mode, max_slides)
    source_count = _source_count_hint(payload)
    if source_count and max_slides is None:
        if mode == "short":
            source_based = round(source_count * 0.25)
        elif mode == "medium":
            source_based = round(source_count * 0.5)
        else:
            source_based = round(source_count * 0.75)
        return max(low, min(high, source_based))

    arabic_script = str(payload.get("arabic_transcript") or "")
    explanation = str(payload.get("english_explanation") or "")
    source_len = len(arabic_script.strip()) or int(len(explanation.strip()) * 0.8)
    if source_len <= 0:
        return high

    chars_per_slide = MODE_CHARS_PER_SLIDE.get(mode, MODE_CHARS_PER_SLIDE["medium"])
    inferred = round(source_len / chars_per_slide)
    return max(low, min(high, inferred))


def _clean_for_prompt(text: str, max_chars: int) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n").strip()
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n...[truncated for prompt budget]"


def build_user_prompt(
    payload: dict[str, Any],
    *,
    topic_title: str,
    mode: str,
    target_slides: int,
) -> str:
    low, high = MODE_RANGES.get(mode, MODE_RANGES["medium"])
    source_count = _source_count_hint(payload)
    english_explanation = _clean_for_prompt(str(payload.get("english_explanation") or ""), 14000)
    friendly_script = _clean_for_prompt(str(payload.get("friendly_script") or ""), 7000)
    arabic_script = _clean_for_prompt(str(payload.get("arabic_transcript") or ""), 14000)
    summary_html = _clean_for_prompt(str(payload.get("summary_html") or ""), 4000)

    return f"""\
Topic title: {topic_title or "Infer from source"}
Mode: {mode}
Suggested slide range for this mode: {low}-{high} slides
Content-based planning target: about {target_slides} slides
Original document slide/page count hint: {source_count or "not provided"}

Creative brief:
Build a coherent educational slide deck that a student can learn from.
Each slide should pair RICH Arabic narration with the best possible English
bullet anchors — bullets are what the student sees; narration is what they hear.

Planning instructions:
1. Use the English explanation as your primary guide for conceptual depth and accuracy.
2. Use the Arabic script as the starting narration, but freely expand it to be
   thorough and engaging — add analogies, examples, or deeper explanations when useful.
3. Bullets must be the sharpest possible visual summary of what the narration explains.
   Ask: "If the student only read the bullets, would they capture the key ideas?"
4. The first slide must introduce the topic with real content using 'title_bullets' or
   'concept'. Include the Papyrus greeting in its narration naturally.
5. Avoid generic section_break/title_only slides. Use only for major new blocks in
   long decks (>15 slides), with narration >= 250 chars previewing the block.
6. If a topic's narration is naturally long (600-900 chars), split it into two slides
   rather than compressing the explanation.
7. Concept slides may use "Term | قصير Arabic gloss" format for bilingual term clarity.
8. Keep the lecture order unless merging repeated content improves flow.
9. Include the opening greeting and closing callout naturally in narration — no
   standalone slides for greetings or farewells.
10. Titles must be English for technical topics. Bullets must be English compact phrases.

=== Full_Explanation English output (primary source for structure and depth) ===
{english_explanation}

=== ScriptGenerator English friendly_script output (tone and order reference) ===
{friendly_script}

=== English_To_Arabic_TTS arabic_script output (narration starting point) ===
{arabic_script}

=== Optional summary_html ===
{summary_html}
"""


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _repair_backslashes(text: str) -> str:
    return _INVALID_BACKSLASH_RE.sub(r"\\\\", text)


def _balanced_slice(text: str, start_char: str, end_char: str) -> str:
    start = text.find(start_char)
    if start < 0:
        return text
    depth = 0
    in_string = False
    escape = False
    for idx in range(start, len(text)):
        ch = text[idx]
        if escape:
            escape = False
            continue
        if ch == "\\":
            escape = True
            continue
        if ch == '"':
            in_string = not in_string
            continue
        if in_string:
            continue
        if ch == start_char:
            depth += 1
        elif ch == end_char:
            depth -= 1
            if depth == 0:
                return text[start : idx + 1]
    return text[start:]


def extract_json_from_response(raw: str) -> Any:
    text = _strip_json_fences(raw)
    candidates = [
        text,
        _balanced_slice(text, "{", "}"),
        _balanced_slice(text, "[", "]"),
    ]

    for candidate in candidates:
        if not candidate.strip():
            continue
        for repaired in (candidate, _repair_backslashes(candidate)):
            try:
                return json.loads(repaired)
            except json.JSONDecodeError:
                pass

    raise ValueError("Model response did not contain parseable JSON.")


def slides_from_model_json(data: Any) -> list[dict[str, Any]]:
    if isinstance(data, dict):
        slides = data.get("slides")
    elif isinstance(data, list):
        slides = data
    else:
        slides = None

    if not isinstance(slides, list):
        raise ValueError("Model JSON must be a slide array or an object with a 'slides' array.")
    return validate_and_normalise_slides(slides, require_section_break=False)


def validate_slide_contract(
    slides: list[dict[str, Any]],
    target_slides: int,
    *,
    hard_max_slides: int | None = None,
) -> list[dict[str, Any]]:
    normalised = validate_and_normalise_slides(slides, require_section_break=False)
    if hard_max_slides is not None and len(normalised) > hard_max_slides:
        normalised = normalised[:hard_max_slides]

    # First slide must be content-bearing — not a bare section_break/title_only
    if normalised:
        first = normalised[0]
        if first["layout"] in {"section_break", "title_only"}:
            if not first["bullets"] and not first["concepts"] and len(first["narration"]) < 200:
                raise ValueError(
                    f"First slide is a bare {first['layout']} with weak narration "
                    f"({len(first['narration'])} chars). "
                    "Use 'title_bullets' or 'concept' for the first slide, or provide "
                    "narration >= 200 chars with real content."
                )

    for idx, slide in enumerate(normalised):
        if slide["layout"] not in VALID_LAYOUTS:
            raise ValueError(f"Slide {idx} has unsupported layout {slide['layout']!r}.")
        if not slide["narration"]:
            raise ValueError(f"Slide {idx} has empty narration.")
        if not isinstance(slide["bullets"], list):
            raise ValueError(f"Slide {idx} bullets must be a list.")
        if not isinstance(slide["concepts"], list):
            raise ValueError(f"Slide {idx} concepts must be a list.")
        if len(slide["narration"]) < MIN_TTS_NARRATION_CHARS:
            raise ValueError(
                f"Slide {idx} narration is too short for TTS "
                f"({len(slide['narration'])} chars)."
            )
        visible_content = bool(slide["bullets"] or slide["concepts"] or slide.get("equation") or slide.get("code"))
        if slide["layout"] not in {"section_break", "title_only"} and not visible_content:
            raise ValueError(f"Slide {idx} has no visible educational content.")
        if slide["layout"] in {"section_break", "title_only"} and len(slide["narration"]) < 200:
            raise ValueError(
                f"Slide {idx} is a {slide['layout']} with weak narration "
                f"({len(slide['narration'])} chars); "
                "section_break/title_only slides need >= 200 chars of meaningful narration."
            )
    return normalised


def _pad_short_narrations(slides: list[dict[str, Any]]) -> None:
    for slide in slides:
        narration = str(slide.get("narration") or "").strip()
        if len(narration) >= MIN_TTS_NARRATION_CHARS:
            continue

        title = str(slide.get("title") or "المحاضرة").strip()
        if slide.get("layout") == "section_break":
            slide["narration"] = (
                f"أعزائي المشاهدين، هنبدأ دلوقتي جزء بعنوان {title}. "
                "ركزوا معايا لأننا هنرتب الفكرة خطوة بخطوة وبأسلوب بسيط."
            )
        else:
            slide["narration"] = (
                f"في الجزء ده هنشرح {title}. "
                "خلينا نمشي بهدوء ونربط الفكرة باللي قبلها عشان الصورة تبقى واضحة."
            )


def call_groq(
    messages: list[dict[str, str]],
    *,
    model: str,
    max_tokens: int,
    temperature: float,
    use_json_mode: bool = True,
) -> str:
    client = _load_client()
    for attempt in range(MAX_RETRIES):
        try:
            kwargs: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if use_json_mode:
                kwargs["response_format"] = {"type": "json_object"}

            response = client.chat.completions.create(**kwargs)
            content = response.choices[0].message.content
            if not content or not content.strip():
                raise ValueError("Empty response content from model.")
            return content
        except Exception as exc:
            err = str(exc).lower()
            if use_json_mode and any(k in err for k in ("response_format", "json_object", "unsupported")):
                return call_groq(
                    messages,
                    model=model,
                    max_tokens=max_tokens,
                    temperature=temperature,
                    use_json_mode=False,
                )
            if any(k in err for k in ("413", "request too large", "request entity too large")):
                raise
            if attempt == MAX_RETRIES - 1:
                raise
            wait = 2 ** attempt
            print(f"[groq] transient error, retry {attempt + 1}/{MAX_RETRIES} in {wait}s: {exc}", file=sys.stderr)
            time.sleep(wait)

    raise RuntimeError("Exhausted Groq retries.")


def generate_slides_with_groq(
    input_path: Path,
    *,
    topic_title: str = "",
    mode: str = "medium",
    max_slides: int | None = None,
    max_tokens: int | None = None,
    model: str = MODEL_NAME,
    temperature: float = DEFAULT_TEMPERATURE,
) -> list[dict[str, Any]]:
    payload = load_text_services_payload(input_path)
    if payload.get("slides"):
        return validate_and_normalise_slides(payload["slides"], require_section_break=False)

    mode = (mode or payload.get("mode") or "medium").strip().lower()
    target_slides = infer_slide_count(payload, mode, max_slides)
    max_tokens = max_tokens or MODE_MAX_TOKENS.get(mode, MODE_MAX_TOKENS["medium"])
    user_prompt = build_user_prompt(
        payload,
        topic_title=topic_title,
        mode=mode,
        target_slides=target_slides,
    )

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_prompt},
    ]

    last_error: Exception | None = None
    raw = ""
    for attempt in range(1, MAX_RETRIES + 1):
        try:
            raw = call_groq(
                messages,
                model=model,
                max_tokens=max_tokens,
                temperature=temperature,
                use_json_mode=True,
            )
            data = extract_json_from_response(raw)
            slides = slides_from_model_json(data)
            slides = validate_slide_contract(slides, target_slides, hard_max_slides=max_slides)
            print(f"[slides] accepted {len(slides)} slide(s) on attempt {attempt}")
            return slides
        except Exception as exc:
            last_error = exc
            print(f"[slides] attempt {attempt} failed: {exc}", file=sys.stderr)
            retry_user = (
                f"{RETRY_PROMPT}\n\n"
                f"Validation error: {exc}\n\n"
                f"Previous response:\n{raw[:6000]}"
            )
            messages = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
                {"role": "assistant", "content": raw or "{}"},
                {"role": "user", "content": retry_user},
            ]

    raise RuntimeError(f"Failed to generate valid slide JSON after {MAX_RETRIES} attempts: {last_error}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Generate video slide JSON from text_services output using Groq GPT-OSS.")
    parser.add_argument("--input", required=True, type=Path, help="Text-services bundle JSON.")
    parser.add_argument("--output", required=True, type=Path, help="Output raw slide array JSON.")
    parser.add_argument("--mode", choices=["short", "medium", "detailed"], default="medium")
    parser.add_argument("--topic-title", default="", help="Optional first-slide/topic title.")
    parser.add_argument("--max-slides", type=int, default=None, help="Override mode-based slide cap.")
    parser.add_argument("--max-tokens", type=int, default=None,
                        help="Override max response tokens. Defaults: short=7000, medium=10000, detailed=14000.")
    parser.add_argument("--model", default=MODEL_NAME, help="Groq model id. Default: openai/gpt-oss-120b.")
    parser.add_argument("--temperature", type=float, default=DEFAULT_TEMPERATURE)
    args = parser.parse_args(argv)

    slides = generate_slides_with_groq(
        args.input,
        topic_title=args.topic_title,
        mode=args.mode,
        max_slides=args.max_slides,
        max_tokens=args.max_tokens,
        model=args.model,
        temperature=args.temperature,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(slides, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(slides)} slides to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

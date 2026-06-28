"""
Convert text_services output into video_generation slide JSON.

The preferred path is:
  document_service extraction -> text_services explanation/script/transcript
  -> this adapter -> video_generation/video_pipeline.py

The adapter accepts the current text_services endpoint wrappers directly:
  {"explanation": "..."}
  {"friendly_script": "...", "ssml_format": "..."}
  {"arabic_script": "...", "ssml_format": "..."}
or a combined bundle containing those fields.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any


VALID_LAYOUTS = {
    "section_break",
    "title_only",
    "title_bullets",
    "concept",
    "equation",
    "code",
}

TRANSCRIPT_KEYS = {
    "arabic_transcript",
    "arabic_script",
    "arabic_tts_script",
    "transcript_ar",
    "transcript_text_ar",
    "ar_transcript",
    "voiceover_ar",
    "narration_ar",
    "transcript_text",
}

FRIENDLY_SCRIPT_KEYS = {
    "friendly_script",
    "english_script",
    "tts_script",
    "script_en",
    "voice_script_en",
}

EXPLANATION_KEYS = {
    "detailed_explanation_en",
    "english_detailed_explanation",
    "explanation_en",
    "full_explanation_en",
    "detailed_explanation",
    "explanation",
}

SUMMARY_KEYS = {
    "summary_html",
    "summary",
}

DOCUMENT_TEXT_KEYS = {
    "full_text",
    "markdown",
    "text",
    "content",
    "document_text",
    "extracted_text",
}

MODE_TO_MAX_SLIDES = {
    "short": 5,
    "medium": 8,
    "detailed": 14,
}


STRUCTURE_SYSTEM_PROMPT = """\
You convert text_services lecture outputs into JSON slides for an Arabic
educational video pipeline.

Output ONLY a valid JSON array. No markdown fences, no commentary.

Each array item must be an object with:
- title: string, English for technical/academic topics
- layout: one of ["section_break", "title_only", "title_bullets", "concept", "equation", "code"]
- bullets: array of compact English phrases (3-10 words each), max 6 items
- concepts: array of 2-5 English key terms for concept slides, otherwise []
- narration: Egyptian Arabic voiceover for TTS. Keep English technical terms in Latin script.
- equation: LaTeX string or null
- code: code string or null
- code_language: string, default "python"

Rules:
- The first slide must be 'title_bullets' or 'concept' with real educational content.
- Titles must be English for technical topics. Use Arabic only for non-technical cultural phrases.
- Bullets must be compact English phrases, not Arabic sentences and not transcript copies.
- Do not copy transcript paragraphs into visual bullets.
- Use concept layout for definitions or groups of key terms (English labels).
- Use title_bullets for explanations with bullet-point lists.
- Use equation only when there is a real formula. Never invent formulas.
- Narration must be natural Egyptian Arabic with English technical terms.
- Respect the requested mode:
  - short: compact overview, 4-6 slides
  - medium: balanced lecture, 7-10 slides
  - detailed: deeper lecture, 11-16 slides
"""


def _normalise_key(key: str) -> str:
    return key.strip().lower().replace("-", "_").replace(" ", "_")


def _walk_text_fields(obj: Any):
    if isinstance(obj, dict):
        for key, value in obj.items():
            normalised = _normalise_key(str(key))
            if isinstance(value, str) and value.strip():
                yield normalised, value.strip()
            else:
                yield from _walk_text_fields(value)
    elif isinstance(obj, list):
        for item in obj:
            yield from _walk_text_fields(item)


def _first_text(obj: Any, keys: set[str]) -> str:
    for key, value in _walk_text_fields(obj):
        if key in keys:
            return value
    return ""


def _document_text_from_elements(obj: Any) -> str:
    if not isinstance(obj, dict):
        return ""
    elements = obj.get("elements")
    if not isinstance(elements, list):
        return ""

    parts: list[str] = []
    for element in elements:
        if not isinstance(element, dict):
            continue
        content = str(element.get("content") or "").strip()
        if not content:
            continue
        element_type = str(element.get("element_type") or "")
        if element_type in {"image_description", "figure"}:
            parts.append(f"[Visual: {content}]")
        else:
            parts.append(content)
    return "\n\n".join(parts)


def load_text_services_payload(path: Path) -> dict[str, Any]:
    raw = path.read_text(encoding="utf-8").strip()
    if not raw:
        raise ValueError(f"Input is empty: {path}")

    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        return {
            "source_shape": "plain_text",
            "document_text": raw,
            "english_explanation": "",
            "friendly_script": "",
            "arabic_transcript": "",
            "summary_html": "",
        }

    if isinstance(parsed, list):
        return {
            "source_shape": "slides",
            "slides": parsed,
            "document_text": "",
            "english_explanation": "",
            "friendly_script": "",
            "arabic_transcript": "",
            "summary_html": "",
        }

    if not isinstance(parsed, dict):
        raise ValueError("Input JSON must be an object or slide array.")

    slides = parsed.get("slides")
    if isinstance(slides, list):
        return {
            "source_shape": "slides_wrapper",
            "slides": slides,
            "document_text": "",
            "english_explanation": "",
            "friendly_script": "",
            "arabic_transcript": "",
            "summary_html": "",
        }

    extraction = parsed.get("document_extraction")
    if not isinstance(extraction, dict):
        extraction = parsed.get("extraction") if isinstance(parsed.get("extraction"), dict) else parsed

    document_text = (
        _first_text(parsed, DOCUMENT_TEXT_KEYS)
        or _document_text_from_elements(extraction)
        or _document_text_from_elements(parsed)
    )

    return {
        "source_shape": "text_services",
        "document_text": document_text,
        "english_explanation": _first_text(parsed, EXPLANATION_KEYS),
        "friendly_script": _first_text(parsed, FRIENDLY_SCRIPT_KEYS),
        "arabic_transcript": _first_text(parsed, TRANSCRIPT_KEYS),
        "summary_html": _first_text(parsed, SUMMARY_KEYS),
        "mode": _first_text(parsed, {"mode", "detail_mode", "video_mode"}),
        "raw": parsed,
    }


def load_document_payload(path: Path) -> dict[str, Any]:
    """Backward-compatible alias for older callers."""
    return load_text_services_payload(path)


def _strip_json_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text, flags=re.IGNORECASE)
        text = re.sub(r"\s*```$", "", text)
    return text.strip()


def _extract_json_array(text: str) -> str:
    text = _strip_json_fence(text)
    if text.startswith("["):
        return text
    start = text.find("[")
    end = text.rfind("]")
    if start >= 0 and end > start:
        return text[start : end + 1]
    return text


def _call_llm(endpoint: str, payload: dict[str, str], timeout: int) -> list[dict[str, Any]]:
    request_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    request = urllib.request.Request(
        endpoint,
        data=request_body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        response_text = response.read().decode("utf-8")

    parsed = json.loads(_extract_json_array(response_text))
    if isinstance(parsed, dict) and isinstance(parsed.get("slides"), list):
        parsed = parsed["slides"]
    if not isinstance(parsed, list):
        raise ValueError(f"LLM endpoint returned {type(parsed).__name__}, expected slide array.")
    return parsed


def build_llm_user_prompt(payload: dict[str, Any], *, topic_title: str, max_slides: int, mode: str) -> str:
    document_text = payload.get("document_text", "")
    english_explanation = payload.get("english_explanation", "")
    friendly_script = payload.get("friendly_script", "")
    arabic_transcript = payload.get("arabic_transcript", "")
    summary_html = payload.get("summary_html", "")

    return f"""\
Target topic title: {topic_title or "Infer from the lecture"}
Mode: {mode}
Maximum slides: {max_slides}

Use the Arabic transcript as the main source for slide narration. Use the
English detailed explanation as the main source for educational structure.
Use the English friendly script only for tone and flow. Use summary/document
text only as backup context.

=== English detailed explanation from Full_Explanation ===
{english_explanation}

=== English friendly script from ScriptGenerator ===
{friendly_script}

=== Arabic transcript from English_To_Arabic_TTS ===
{arabic_transcript}

=== HTML summary, if available ===
{summary_html}

=== Raw extracted document text, backup only ===
{document_text}
"""


def _sentences(text: str) -> list[str]:
    cleaned = re.sub(r"\s+", " ", text).strip()
    if not cleaned:
        return []
    parts = re.split(r"(?<=[.!?؟])\s+|(?<=،)\s+", cleaned)
    return [part.strip() for part in parts if part.strip()]


def _chunk_sentences(text: str, max_chars: int = 560) -> list[str]:
    chunks: list[str] = []
    current = ""
    for sentence in _sentences(text):
        candidate = f"{current} {sentence}".strip() if current else sentence
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = sentence
    if current:
        chunks.append(current)
    return chunks


def _bulletise_from_english(text: str, limit: int = 4) -> list[str]:
    lines = []
    for raw in re.split(r"\n+|(?<=[.!?])\s+", text):
        item = raw.strip(" -\t\r\n")
        if len(item) < 8:
            continue
        if len(item) > 96:
            item = item[:93].rstrip() + "..."
        lines.append(item)
        if len(lines) >= limit:
            break
    return lines


def fallback_structure(payload: dict[str, Any], *, topic_title: str, max_slides: int) -> list[dict[str, Any]]:
    arabic_transcript = str(payload.get("arabic_transcript") or "").strip()
    english_explanation = str(payload.get("english_explanation") or "").strip()
    friendly_script = str(payload.get("friendly_script") or "").strip()
    document_text = str(payload.get("document_text") or "").strip()

    source_for_narration = arabic_transcript or friendly_script or document_text or english_explanation
    title = topic_title or _infer_title(document_text, english_explanation) or "المحاضرة"

    slides: list[dict[str, Any]] = [
        {
            "title": title,
            "layout": "section_break",
            "bullets": [],
            "concepts": [],
            "narration": source_for_narration[:520] or title,
            "equation": None,
            "code": None,
            "code_language": "python",
        }
    ]

    chunks = _chunk_sentences(source_for_narration, max_chars=560)
    if not chunks and document_text:
        chunks = _chunk_sentences(document_text, max_chars=560)

    bullet_source = english_explanation or friendly_script or document_text or source_for_narration
    fallback_bullets = _bulletise_from_english(bullet_source, limit=4)

    for idx, chunk in enumerate(chunks[: max(0, max_slides - 1)], start=1):
        bullets = _bulletise_from_english(chunk, limit=4) or fallback_bullets
        slides.append(
            {
                "title": _fallback_slide_title(idx, title, chunk),
                "layout": "title_bullets",
                "bullets": bullets,
                "concepts": [],
                "narration": chunk,
                "equation": None,
                "code": None,
                "code_language": "python",
            }
        )

    return slides[:max_slides]


def _infer_title(document_text: str, english_explanation: str) -> str:
    for line in (document_text or english_explanation).splitlines():
        cleaned = line.strip()
        if 4 <= len(cleaned) <= 80 and not cleaned.startswith(("http://", "https://")):
            return cleaned
    return ""


def _fallback_slide_title(index: int, topic_title: str, chunk: str) -> str:
    lower = chunk.lower()
    if "centrality" in lower:
        return "Centrality في الشبكات"
    if "node" in lower or "edge" in lower:
        return "Nodes و Edges"
    if "social network analysis" in lower:
        return "Social Network Analysis"
    if index == 1:
        return f"مقدمة عن {topic_title}"
    return f"جزء {index}"


def validate_and_normalise_slides(
    slides: list[dict[str, Any]],
    *,
    require_section_break: bool = True,
) -> list[dict[str, Any]]:
    if not slides:
        raise ValueError("No slides produced.")

    normalised: list[dict[str, Any]] = []
    for idx, raw in enumerate(slides):
        if not isinstance(raw, dict):
            raise ValueError(f"Slide {idx} is not an object.")
        title = str(raw.get("title") or "").strip()
        if not title:
            raise ValueError(f"Slide {idx} missing title.")
        layout = str(raw.get("layout") or "title_bullets").strip()
        if layout not in VALID_LAYOUTS:
            layout = "title_bullets"

        bullets = raw.get("bullets") if isinstance(raw.get("bullets"), list) else []
        concepts = raw.get("concepts") if isinstance(raw.get("concepts"), list) else []

        slide = {
            "title": title,
            "layout": layout,
            "bullets": [str(item).strip() for item in bullets if str(item).strip()][:8],
            "concepts": [str(item).strip() for item in concepts if str(item).strip()][:5],
            "narration": str(
                raw.get("narration")
                or raw.get("transcript")
                or raw.get("voiceover")
                or title
            ).strip(),
            "equation": raw.get("equation"),
            "code": raw.get("code"),
            "code_language": str(raw.get("code_language") or "python"),
        }
        normalised.append(slide)

    if require_section_break and normalised[0]["layout"] != "section_break":
        normalised.insert(
            0,
            {
                "title": normalised[0]["title"],
                "layout": "section_break",
                "bullets": [],
                "concepts": [],
                "narration": normalised[0]["title"],
                "equation": None,
                "code": None,
                "code_language": "python",
            },
        )

    return normalised


def resolve_max_slides(mode: str, max_slides: int | None) -> int:
    if max_slides is not None:
        return max_slides
    return MODE_TO_MAX_SLIDES.get(mode, MODE_TO_MAX_SLIDES["medium"])


def convert(
    input_path: Path,
    *,
    endpoint: str = "",
    timeout: int = 120,
    topic_title: str = "",
    max_slides: int | None = None,
    mode: str = "medium",
) -> list[dict[str, Any]]:
    payload = load_text_services_payload(input_path)
    if payload.get("slides"):
        return validate_and_normalise_slides(payload["slides"])

    mode = (mode or payload.get("mode") or "medium").strip().lower()
    max_slides = resolve_max_slides(mode, max_slides)

    if endpoint:
        user_prompt = build_llm_user_prompt(
            payload,
            topic_title=topic_title,
            max_slides=max_slides,
            mode=mode,
        )
        try:
            slides = _call_llm(
                endpoint,
                {"system": STRUCTURE_SYSTEM_PROMPT, "user": user_prompt},
                timeout,
            )
            return validate_and_normalise_slides(slides)[:max_slides]
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError, ValueError) as exc:
            print(f"[document_to_video_json] LLM unavailable or invalid ({exc}); using fallback.", file=sys.stderr)

    return validate_and_normalise_slides(
        fallback_structure(payload, topic_title=topic_title, max_slides=max_slides)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Convert text_services output to video_generation slide JSON.")
    parser.add_argument("--input", required=True, type=Path, help="Input JSON or plain text file.")
    parser.add_argument("--output", required=True, type=Path, help="Output slide JSON path.")
    parser.add_argument("--llm-endpoint", default="", help="Optional GPT-OSS slide-structuring endpoint.")
    parser.add_argument("--timeout", type=int, default=120, help="LLM request timeout in seconds.")
    parser.add_argument("--topic-title", default="", help="Optional title for the first slide.")
    parser.add_argument("--mode", choices=["short", "medium", "detailed"], default="medium",
                        help="Controls default slide count and LLM instruction.")
    parser.add_argument("--max-slides", type=int, default=None,
                        help="Override maximum slides. Defaults: short=5, medium=8, detailed=14.")
    args = parser.parse_args(argv)

    slides = convert(
        args.input,
        endpoint=args.llm_endpoint,
        timeout=args.timeout,
        topic_title=args.topic_title,
        max_slides=args.max_slides,
        mode=args.mode,
    )

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(slides, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Wrote {len(slides)} slides to {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""
test_pipeline.py
----------------
Offline tests — validate slide structuring, scene code generation,
chunking logic, and config defaults WITHOUT requiring Manim or Habibi installed.

Run with:  pytest test_pipeline.py -v
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

# ── slide_renderer tests ──────────────────────────────────────────────────

def test_scene_code_all_layouts():
    """Generated scene code for every layout should be valid Python."""
    from slide_renderer import _build_scene_code, RendererConfig
    cfg = RendererConfig()

    layouts = [
        {"title": "مقدمة", "layout": "section_break"},
        {"title": "العنوان فقط", "layout": "title_only"},
        {"title": "شرح", "layout": "title_bullets",
         "bullets": ["نقطة أولى", "second point about ML"]},
        {"title": "مفاهيم أساسية", "layout": "concept",
         "concepts": ["Gradient Descent", "Learning Rate"],
         "bullets": ["بيتعلم من البيانات", "بيحسّن نفسه"]},
        {"title": "المعادلة", "layout": "equation",
         "equation": r"J(\theta) = \frac{1}{2m}\sum_{i=1}^{m}(h_\theta(x^{(i)}) - y^{(i)})^2",
         "bullets": ["J هي الـ cost function"]},
        {"title": "كود Python", "layout": "code",
         "code": "import numpy as np\nx = np.zeros((3, 3))"},
    ]

    for slide in layouts:
        code = _build_scene_code(slide, idx=0, cfg=cfg)
        # Must be importable Python (basic syntax check via compile)
        try:
            compile(code, "<string>", "exec")
        except SyntaxError as e:
            assert False, f"Syntax error in layout {slide['layout']!r}: {e}\n\nCode:\n{code}"
    print("✓ All layouts produce valid Python")


def test_scene_code_special_chars():
    """Titles with quotes and backslashes should not break scene code."""
    from slide_renderer import _build_scene_code, RendererConfig
    slide = {
        "title": 'إيه الـ "backpropagation" وليه مهمة؟',
        "layout": "title_bullets",
        "bullets": ['يحسب الـ gradient', r'يستخدم "chain rule"'],
    }
    code = _build_scene_code(slide, idx=5, cfg=RendererConfig())
    compile(code, "<string>", "exec")
    print("✓ Special chars handled correctly")


def test_duration_estimates():
    """Duration estimates should be positive and scale with content."""
    from slide_renderer import estimate_scene_duration, RendererConfig
    cfg = RendererConfig()

    s_few  = {"layout": "title_bullets", "bullets": ["a", "b"]}
    s_many = {"layout": "title_bullets", "bullets": ["a", "b", "c", "d", "e", "f"]}
    assert estimate_scene_duration(s_few, cfg) < estimate_scene_duration(s_many, cfg)

    s_eq   = {"layout": "equation", "equation": r"E=mc^2", "bullets": []}
    assert estimate_scene_duration(s_eq, cfg) > 2.0
    print("✓ Duration estimates scale correctly")


# ── tts_engine tests ─────────────────────────────────────────────────────

def test_text_chunking():
    """Long narrations should be split at sentence boundaries."""
    from tts_engine import _split_into_chunks

    short = "النهارده حنتكلم عن الـ gradient descent."
    assert _split_into_chunks(short, max_chars=200) == [short]

    long_text = (
        "النهارده حنتكلم عن موضوع مهم جداً. "
        "الـ gradient descent هو الأساس في كل حاجة بنعملها. "
        "بيساعدنا إننا نوصل للـ minimum بشكل تدريجي. "
        "وده بيحصل عن طريق حساب الـ derivative. "
        "ومن كده بنحدّث الـ weights بتاعتنا."
    )
    chunks = _split_into_chunks(long_text, max_chars=80)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    print(f"✓ Long text split into {len(chunks)} chunks, all ≤ 80 chars")


def test_text_preprocessing():
    """Preprocessing should strip excess whitespace but preserve Arabic + EN."""
    from tts_engine import _preprocess_text, TTSConfig
    cfg = TTSConfig(use_phonemes=False)

    text = "النهارده   حنتكلم  عن   machine learning  "
    result = _preprocess_text(text, cfg)
    assert "  " not in result
    assert "machine learning" in result
    print("✓ Text preprocessing normalises whitespace, preserves code-switching")


# ── video_pipeline tests ──────────────────────────────────────────────────

def test_slide_narration_uses_transcript_only():
    """Visual slide text should not be appended to spoken narration."""
    from tts_engine import _slide_narration

    slide = {
        "title": "What is ML?",
        "narration": "This is the exact narration.",
        "concepts": ["Supervised Learning", "Unsupervised Learning"],
        "bullets": ["Learns from data", "Improves with feedback"],
    }
    result = _slide_narration(slide)
    assert result == "This is the exact narration."
    assert "Supervised Learning" not in result
    assert "Learns from data" not in result
    print("OK: slide narration uses only transcript/narration text")


def test_tts_defaults_are_conservative_for_video_generation():
    """Default video-generation TTS should use the safer Chatterbox preset."""
    from tts_engine import TTSConfig

    cfg = TTSConfig()
    assert cfg.backend == "ali_chatterbox_dahih_lora"
    assert cfg.generation_preset == "conservative"
    assert cfg.max_chunk_chars >= 200
    assert cfg.min_chunk_chars >= 100
    assert cfg.max_duration_guard is True
    print("OK: default TTS config is conservative")


def test_fallback_structurer():
    """Fallback markdown structurer should produce valid slide dicts."""
    from video_pipeline import _fallback_structure

    md = """# Introduction to Machine Learning

## What is ML?
- Learning from data
- Making predictions

## Types of Learning
- Supervised
- Unsupervised
"""
    slides = _fallback_structure(md)
    assert len(slides) >= 2
    assert slides[0]["layout"] == "section_break"
    for s in slides:
        assert "title" in s
        assert "layout" in s
        assert "bullets" in s
        assert isinstance(s["bullets"], list)
    print(f"✓ Fallback structurer produced {len(slides)} valid slides")


def test_slide_validation():
    """Pipeline validator should fill defaults and catch missing titles."""
    from video_pipeline import VideoPipeline

    slides = [
        {"title": "Test Slide"},                    # minimal valid
        {"title": "With Layout", "layout": "concept"},
    ]
    VideoPipeline._validate_slides(slides)          # should not raise
    assert slides[0].get("bullets") == []
    assert slides[0].get("concepts") == []

    # Missing title should raise
    try:
        VideoPipeline._validate_slides([{"layout": "title_bullets"}])
        assert False, "Should have raised ValueError"
    except ValueError:
        pass
    print("✓ Validation fills defaults and catches missing title")


def test_config_base_dir():
    """PipelineConfig base_dir should propagate to sub-module configs."""
    from video_pipeline import VideoPipeline, PipelineConfig

    pipeline = VideoPipeline(pipeline_cfg=PipelineConfig(base_dir="test_output"))
    assert "test_output" in pipeline.renderer_cfg.output_dir
    assert "test_output" in pipeline.tts_cfg.output_dir
    assert "test_output" in pipeline.compositor_cfg.output_path
    print("✓ base_dir propagates to all sub-module configs")


# ── Run all ──────────────────────────────────────────────────────────────

def test_document_to_video_json_fallback():
    """Text-services output should convert to valid video slide JSON offline."""
    from document_to_video_json import convert

    fixture = (
        Path(__file__).parent
        / "tests"
        / "fixtures"
        / "lecture8_text_services_mock_outputs.json"
    )
    slides = convert(
        fixture,
        topic_title="Social Network Analysis",
        mode="short",
    )
    assert len(slides) >= 2
    assert slides[0]["layout"] == "section_break"
    for slide in slides:
        assert slide["title"]
        assert slide["layout"] in {
            "section_break", "title_only", "title_bullets",
            "concept", "equation", "code",
        }
        assert isinstance(slide["bullets"], list)
        assert isinstance(slide["concepts"], list)
        assert slide["narration"]
    print(f"OK: document adapter produced {len(slides)} valid slides")


def test_text_services_to_video_json_groq_parsing():
    """Groq slide generator should parse and validate model-shaped JSON offline."""
    from text_services_to_video_json_groq import (
        extract_json_from_response,
        infer_slide_count,
        slides_from_model_json,
    )
    from document_to_video_json import load_text_services_payload

    raw = """```json
{"slides":[{"title":"Intro","layout":"section_break","bullets":[],"concepts":[],"narration":"أهلا بكم","equation":null,"code":null,"code_language":"python"}]}
```"""
    data = extract_json_from_response(raw)
    slides = slides_from_model_json(data)
    assert len(slides) == 1
    assert slides[0]["layout"] == "section_break"

    content_first = extract_json_from_response(
        '{"slides":[{"title":"Social Network Analysis","layout":"title_bullets",'
        '"bullets":["Actors become nodes"],"concepts":[],"narration":"أهلا بكم، النهارده هنبدأ بشرح Social Network Analysis من خلال nodes و edges وعلاقاتهم ببعض.","equation":null,"code":null,"code_language":"python"}]}'
    )
    content_slides = slides_from_model_json(content_first)
    assert len(content_slides) == 1
    assert content_slides[0]["layout"] == "title_bullets"

    fixture = (
        Path(__file__).parent
        / "tests"
        / "fixtures"
        / "lecture8_text_services_mock_outputs.json"
    )
    payload = load_text_services_payload(fixture)
    assert 8 <= infer_slide_count(payload, "short") <= 12
    assert 13 <= infer_slide_count(payload, "medium") <= 17
    assert 18 <= infer_slide_count(payload, "detailed") <= 24
    print("OK: Groq slide parser handles model-shaped JSON")


def test_first_slide_must_have_content():
    """validate_slide_contract must reject a bare section_break as the first slide."""
    from text_services_to_video_json_groq import validate_slide_contract

    bare_intro = [
        {
            "title": "Social Network Analysis",
            "layout": "section_break",
            "bullets": [],
            "concepts": [],
            "narration": "أهلا بكم في شرح اليوم",
            "equation": None, "code": None, "code_language": "python",
        }
    ]
    try:
        validate_slide_contract(bare_intro, target_slides=10)
        assert False, "Should have raised ValueError for bare first-slide section_break"
    except ValueError as e:
        assert "first slide" in str(e).lower() or "bare" in str(e).lower()

    rich_first = [
        {
            "title": "Social Network Analysis",
            "layout": "title_bullets",
            "bullets": ["Actors → nodes", "Relationships → edges"],
            "concepts": [],
            "narration": "أعزائي المشاهدين أهلا بكم في شرح جديد من papyrus. النهارده هنتكلم عن Social Network Analysis وهي طريقة تحليل الشبكات الاجتماعية من خلال تمثيل الـ actors كـ nodes والعلاقات كـ edges.",
            "equation": None, "code": None, "code_language": "python",
        }
    ]
    result = validate_slide_contract(rich_first, target_slides=10)
    assert result[0]["layout"] == "title_bullets"
    print("OK: first-slide content check works correctly")


def test_scene_code_adaptive_bullet_sizing():
    """Scene code should use smaller font and tighter spacing for many bullets."""
    from slide_renderer import _build_scene_code, RendererConfig
    cfg = RendererConfig()

    slide_few = {
        "title": "Centrality Measures",
        "layout": "title_bullets",
        "bullets": ["Degree centrality", "Betweenness centrality"],
    }
    slide_many = {
        "title": "Centrality Measures",
        "layout": "title_bullets",
        "bullets": [
            "Degree = direct connections",
            "Closeness = avg path to all nodes",
            "Betweenness = shortest path broker",
            "PageRank = random walk probability",
            "Eigenvector = neighbor importance",
            "Katz = damped path count",
            "Harmonic = inverse distance sum",
        ],
    }
    code_few = _build_scene_code(slide_few, idx=0, cfg=cfg)
    code_many = _build_scene_code(slide_many, idx=1, cfg=cfg)

    # Few bullets should use larger font (32) than many bullets (27)
    assert "font_size=32" in code_few
    assert "font_size=27" in code_many
    # Many bullets template should have tighter spacing (0.28)
    assert "buff=0.28" in code_many
    compile(code_few, "<string>", "exec")
    compile(code_many, "<string>", "exec")
    print("OK: adaptive bullet sizing produces valid scene code")


def test_scene_code_long_title_uses_smaller_font():
    """Long titles should use smaller font size to avoid overflow."""
    from slide_renderer import _build_scene_code, RendererConfig
    cfg = RendererConfig()

    short_title_slide = {"title": "PageRank", "layout": "title_bullets",
                         "bullets": ["Random walk probability"]}
    long_title_slide = {"title": "Neighbourhood Aggregation in Graph Neural Networks",
                        "layout": "title_bullets", "bullets": ["Aggregate neighbor features"]}

    code_short = _build_scene_code(short_title_slide, idx=0, cfg=cfg)
    code_long = _build_scene_code(long_title_slide, idx=1, cfg=cfg)

    # Short title (8 chars) → font_size=56; long title (50+ chars) → smaller
    assert "font_size=56" in code_short
    assert "font_size=44" in code_long
    compile(code_short, "<string>", "exec")
    compile(code_long, "<string>", "exec")
    print("OK: long titles use smaller font size")


if __name__ == "__main__":
    tests = [
        test_scene_code_all_layouts,
        test_scene_code_special_chars,
        test_duration_estimates,
        test_text_chunking,
        test_text_preprocessing,
        test_slide_narration_uses_transcript_only,
        test_tts_defaults_are_conservative_for_video_generation,
        test_fallback_structurer,
        test_slide_validation,
        test_config_base_dir,
        test_document_to_video_json_fallback,
        test_text_services_to_video_json_groq_parsing,
        test_first_slide_must_have_content,
        test_scene_code_adaptive_bullet_sizing,
        test_scene_code_long_title_uses_smaller_font,
    ]
    failed = 0
    for t in tests:
        try:
            t()
        except Exception as e:
            print(f"✗ {t.__name__}: {e}")
            failed += 1

    print(f"\n{'All tests passed!' if not failed else f'{failed} test(s) failed.'}")
    sys.exit(failed)

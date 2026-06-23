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

if __name__ == "__main__":
    tests = [
        test_scene_code_all_layouts,
        test_scene_code_special_chars,
        test_duration_estimates,
        test_text_chunking,
        test_text_preprocessing,
        test_fallback_structurer,
        test_slide_validation,
        test_config_base_dir,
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

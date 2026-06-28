# Video Generation Test Fixtures

These fixtures are structured slide lists for the current Manim-based renderer.
They intentionally avoid `episode1.json` and do not depend on transcript parsing.

## Cases

- `01_short_ml_basics.json`: short, 4 slides, mixed Arabic/English, one equation.
- `02_medium_biology_cell_energy.json`: medium, 7 slides, biology concepts and ATP equation.
- `03_medium_history_science_in_egypt.json`: medium, 7 slides, history/social-science style with mixed terms.
- `04_long_ml_gradient_descent.json`: long, 11 slides, ML concepts, equations, code, long narration.
- `05_long_biology_immunity.json`: long, 10 slides, biology concepts and long narration.

## Run From Project Root

```powershell
$py = ".\audio_gen\Namaa_tts\Scripts\python.exe"
$ref = ".\video_generation\reference.wav"

& $py ".\video_generation\video_pipeline.py" --json ".\video_generation\tests\fixtures\01_short_ml_basics.json" --base-dir ".\video_generation\test_outputs\01_short_ml_basics" --output ".\video_generation\test_outputs\01_short_ml_basics.mp4" --ref-audio $ref --no-cache
& $py ".\video_generation\video_pipeline.py" --json ".\video_generation\tests\fixtures\02_medium_biology_cell_energy.json" --base-dir ".\video_generation\test_outputs\02_medium_biology_cell_energy" --output ".\video_generation\test_outputs\02_medium_biology_cell_energy.mp4" --ref-audio $ref --no-cache
& $py ".\video_generation\video_pipeline.py" --json ".\video_generation\tests\fixtures\03_medium_history_science_in_egypt.json" --base-dir ".\video_generation\test_outputs\03_medium_history_science_in_egypt" --output ".\video_generation\test_outputs\03_medium_history_science_in_egypt.mp4" --ref-audio $ref --no-cache
& $py ".\video_generation\video_pipeline.py" --json ".\video_generation\tests\fixtures\04_long_ml_gradient_descent.json" --base-dir ".\video_generation\test_outputs\04_long_ml_gradient_descent" --output ".\video_generation\test_outputs\04_long_ml_gradient_descent.mp4" --ref-audio $ref --no-cache
& $py ".\video_generation\video_pipeline.py" --json ".\video_generation\tests\fixtures\05_long_biology_immunity.json" --base-dir ".\video_generation\test_outputs\05_long_biology_immunity" --output ".\video_generation\test_outputs\05_long_biology_immunity.mp4" --ref-audio $ref --no-cache
```

For faster visual-only iteration, use `--preview N` on any fixture to render one slide.

"""Release policy for the CPU splat-maker UI.

Quick preview is deliberately available, but it is an untrained geometry seed.
The default must be a photo-trained profile so a first-time run is not mistaken
for a finished splat.
"""
from pathlib import Path


def test_cpu_splat_default_is_photo_trained_not_quick_preview():
    app = (Path(__file__).resolve().parents[1] / "app.py").read_text(encoding="utf-8")
    start = app.index('quality = c1.radio("CPU refinement"')
    end = app.index('profiles = {', start)
    selector = app[start:end]
    assert "index=2" in selector
    assert "Quick preview does not train the splats" in selector
    assert 'if quality == "Quick preview"' in selector
    assert "0 training steps" in selector

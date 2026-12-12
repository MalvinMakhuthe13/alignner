"""The buttons under a playing video (components/section_marker): checked in a fake browser
(jsdom) when Node and jsdom are installed, skipped otherwise."""
import os
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


def _node_with_jsdom():
    node = shutil.which("node")
    if not node:
        return None
    r = subprocess.run([node, "-e", "require('jsdom')"], capture_output=True, env=os.environ, cwd=ROOT)
    return node if r.returncode == 0 else None


def test_marker_files_are_there():
    html = (ROOT / "components" / "section_marker" / "index.html").read_text(encoding="utf-8")
    for needed in ("streamlit:componentReady", "streamlit:setComponentValue", "streamlit:setFrameHeight"):
        assert needed in html


def test_marker_marks_sections_while_the_video_plays():
    node = _node_with_jsdom()
    if not node:
        pytest.skip("needs Node with jsdom (npm install jsdom)")
    r = subprocess.run([node, str(ROOT / "tests" / "js" / "section_marker.test.js")],
                       capture_output=True, text=True, timeout=120, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr

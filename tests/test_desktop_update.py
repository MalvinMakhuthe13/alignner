"""Desktop launcher: updating from a GitHub branch zip without git."""
import importlib.util, os, sys, zipfile
from pathlib import Path


def _launcher(tmp_path):
    os.environ["ALIGNNER_HOME"] = str(tmp_path / "home")
    p = Path(__file__).resolve().parents[1] / "desktop" / "alignner_desktop.py"
    spec = importlib.util.spec_from_file_location("alignner_desktop_t", p)
    m = importlib.util.module_from_spec(spec); sys.modules["alignner_desktop_t"] = m
    spec.loader.exec_module(m)
    return m


def test_zip_update_replaces_files_but_keeps_venv(tmp_path):
    m = _launcher(tmp_path)
    root = tmp_path / "Alignner"
    (root / ".venv" / "Scripts").mkdir(parents=True)
    (root / ".venv" / "Scripts" / "python.exe").write_text("keep me")
    (root / "src").mkdir()
    (root / "src" / "sfm.py").write_text("old")
    (root / "my_notes.txt").write_text("mine")
    z = tmp_path / "main.zip"
    with zipfile.ZipFile(z, "w") as f:
        f.writestr("alignner-main/app.py", "new app")
        f.writestr("alignner-main/src/sfm.py", "new sfm")
        f.writestr("alignner-main/src/video.py", "new file")
        f.writestr("alignner-main/.venv/Scripts/python.exe", "SHOULD NOT LAND")
        f.writestr("alignner-main/../escape.txt", "nope")
    n = m.apply_zip_update(z, root)
    assert n == 3
    assert (root / "app.py").read_text() == "new app"
    assert (root / "src" / "sfm.py").read_text() == "new sfm"
    assert (root / "src" / "video.py").read_text() == "new file"
    assert (root / ".venv" / "Scripts" / "python.exe").read_text() == "keep me"
    assert (root / "my_notes.txt").read_text() == "mine"
    assert not (tmp_path / "escape.txt").exists()

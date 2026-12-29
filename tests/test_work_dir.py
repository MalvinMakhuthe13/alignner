"""Where working files go."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import brush_run, work_dir as W  # noqa: E402


def test_work_folder(tmp_path, monkeypatch):
    home, tmp, mine = tmp_path / "home", tmp_path / "tmp", tmp_path / "ssd"
    home.mkdir(), tmp.mkdir()
    monkeypatch.setattr(brush_run, "SETTINGS", home / "settings.json")
    monkeypatch.delenv("ALIGNNER_WORKDIR", raising=False)
    monkeypatch.setattr(W.tempfile, "tempdir", str(tmp))
    monkeypatch.setattr(W, "_AUTO", {})
    monkeypatch.setattr(W, "is_ssd", lambda p: None)
    assert Path(W.make()).parent == tmp
    monkeypatch.setattr(W, "_AUTO", {})
    monkeypatch.setattr(W, "MIN_FREE_GB", 0)
    monkeypatch.setattr(W, "is_ssd", lambda p: Path(p) == home)
    assert W.root() == home / "work"                               # temp on a hard disk: use the SSD
    assert W.choose(str(mine)) == mine and Path(W.make("x_")).parent == mine
    assert W.choose("relative") is None and W.root() == mine
    monkeypatch.setenv("ALIGNNER_WORKDIR", str(tmp_path / "env"))
    assert W.root() == tmp_path / "env"
    monkeypatch.delenv("ALIGNNER_WORKDIR")
    assert W.choose("") == home / "work"

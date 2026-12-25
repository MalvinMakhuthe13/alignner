"""Running Brush from inside Alignner: finding it, the folder it gets, progress, stopping, errors.

Uses tests/fake_brush.py, which answers like Brush (both flag styles) without a graphics card.
"""
import json
import os
import sys
import threading
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import brush_run  # noqa: E402

FAKE = str(Path(__file__).with_name("fake_brush.py"))
pytestmark = pytest.mark.skipif(os.name == "nt", reason="the stand-in Brush is a script with a #! line")


@pytest.fixture(autouse=True)
def own_home(tmp_path, monkeypatch):
    """Settings, downloads and Brush's tuning cache go to a temporary folder."""
    monkeypatch.setattr(brush_run, "SETTINGS", tmp_path / "home" / "settings.json")
    monkeypatch.setattr(brush_run, "BRUSH_DIR", tmp_path / "home" / "brush")
    monkeypatch.delenv("ALIGNNER_BRUSH", raising=False)
    for k in ("FAKE_BRUSH_STYLE", "FAKE_BRUSH_FAIL", "FAKE_BRUSH_SLOW", "FAKE_BRUSH_NO_RESUME"):
        monkeypatch.delenv(k, raising=False)


def make_export(root: Path) -> Path:
    exp = root / "colmap"
    (exp / "images").mkdir(parents=True)
    (exp / "masks").mkdir()
    (exp / "sparse" / "0").mkdir(parents=True)
    for i in range(10):
        (exp / "images" / f"photo_{i:02d}.jpg").write_bytes(b"jpg" * 10)
    (exp / "masks" / "photo_03.png").write_bytes(b"png")
    (exp / "sparse" / "0" / "points3D.txt").write_text(
        "# 3D point list\n" + "".join(f"{i} {i * 0.1} 0 1 200 100 50 0.5\n" for i in range(30)))
    (exp / "sparse" / "0" / "cameras.bin").write_bytes(b"\0" * 8)
    for extra in ("sparse_points.ply", "brush_points.ply", "dense_points.ply", "alignner_report.json"):
        (exp / extra).write_text("not for Brush")
    return exp


def test_reads_both_flag_styles(monkeypatch):
    assert brush_run.inspect(FAKE).steps_flag == "--total-train-iters"
    monkeypatch.setenv("FAKE_BRUSH_STYLE", "old")
    info = brush_run.inspect(FAKE)
    assert info.steps_flag == "--total-steps" and "0.3.0" in info.version


def test_other_programs_are_refused(tmp_path):
    other = tmp_path / "not_brush"
    other.write_text("#!/bin/sh\necho usage: not_brush --verbose\n")
    other.chmod(0o755)
    with pytest.raises(brush_run.BrushError, match="doesn't look like Brush"):
        brush_run.inspect(str(other))
    with pytest.raises(brush_run.BrushError, match="wasn't found"):
        brush_run.inspect(str(tmp_path / "missing"))


def test_brush_gets_photos_and_cameras_but_no_stray_ply(tmp_path):
    exp = make_export(tmp_path)
    data = brush_run.stage(str(exp), str(tmp_path / "run"))
    files = sorted(str(p.relative_to(data)) for p in data.rglob("*") if p.is_file())
    assert "masks/photo_03.png" in files and "sparse/0/points3D.txt" in files
    assert len([f for f in files if f.startswith("images/")]) == 10
    assert not [f for f in files if f.endswith(".ply") or f.endswith(".json")]
    with pytest.raises(brush_run.BrushError, match="Prepare the export"):
        brush_run.stage(str(tmp_path / "nothing"), str(tmp_path / "run2"))


@pytest.mark.parametrize("style", ["new", "old"])
def test_trains_and_brings_the_splat_back(tmp_path, monkeypatch, style):
    if style == "old":
        monkeypatch.setenv("FAKE_BRUSH_STYLE", "old")
    rec = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    exp = make_export(tmp_path)
    seen = []
    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=3000, max_resolution=1280,
                        progress=lambda f, m: seen.append((f, m)), poll=0.01)
    assert Path(r.ply).exists() and r.steps == 3000 and r.splats == 30 and r.psnr is None
    fr = [f for f, _ in seen]
    assert fr == sorted(fr) and fr[-1] == 1.0
    assert not list((tmp_path / "run" / "exports").glob("export_*.ply"))[:-1]  # only the last save is kept
    got = json.loads(rec.read_text())
    a = got["args"]
    assert a[a.index("--total-steps" if style == "old" else "--total-train-iters") + 1] == "3000"
    assert Path(a[a.index("--export-path") + 1]).is_absolute()
    assert a[a.index("--max-resolution") + 1] == "1280" and "--eval-split-every" not in a
    assert not [f for f in got["files"] if f.endswith(".ply")]
    assert Path(got["cwd"]) == brush_run.BRUSH_DIR


def test_unseen_photo_score_is_read(tmp_path):
    exp = make_export(tmp_path)
    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=1000, hold_out=True, poll=0.01)
    assert r.psnr == pytest.approx(27.5) and r.ssim == pytest.approx(0.91)


def test_an_error_in_brush_is_shown(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_FAIL", "1")
    exp = make_export(tmp_path)
    with pytest.raises(brush_run.BrushError, match="out of graphics memory"):
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=2000, poll=0.01)


def test_stopping_ends_brush(tmp_path, monkeypatch):
    monkeypatch.setenv("FAKE_BRUSH_SLOW", "0.2")
    exp = make_export(tmp_path)
    stop = threading.Event()
    threading.Timer(1.0, stop.set).start()
    t0 = time.time()
    with pytest.raises(brush_run.BrushStopped, match="Stopped") as e:
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=20_000, should_stop=stop.is_set,
                        poll=0.05, live=lambda d: None)
    assert time.time() - t0 < 15
    # the last save is handed back, so the run can be kept and carried on from
    assert e.value.step > 0 and Path(e.value.ply).exists() and f"{e.value.step}" in Path(e.value.ply).name


def test_leaving_the_page_ends_brush(tmp_path, monkeypatch):
    """Streamlit stops the script by raising inside a progress update; Brush must not keep running."""
    monkeypatch.setenv("FAKE_BRUSH_SLOW", "0.2")
    exp = make_export(tmp_path)
    procs = []
    real = brush_run.subprocess.Popen

    def spy(*a, **k):
        procs.append(real(*a, **k))
        return procs[-1]
    monkeypatch.setattr(brush_run.subprocess, "Popen", spy)
    calls = []

    def progress(f, m):
        calls.append(f)
        if len(calls) > 20:
            raise KeyboardInterrupt("page changed")
    with pytest.raises(KeyboardInterrupt):
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=100_000, progress=progress, poll=0.05)
    assert procs and procs[0].poll() is not None


def test_finds_brush_where_it_was_put(tmp_path, monkeypatch):
    assert brush_run.find_brush() is None or "fake" not in brush_run.find_brush()
    monkeypatch.setenv("ALIGNNER_BRUSH", FAKE)
    assert brush_run.find_brush() == FAKE
    monkeypatch.delenv("ALIGNNER_BRUSH")
    brush_run.remember(FAKE)                                   # picked once, found next time
    assert brush_run.find_brush() == FAKE
    brush_run.SETTINGS.unlink()
    nested = brush_run.BRUSH_DIR / "app" / "brush-app-x86_64-unknown-linux-gnu" / "brush_app"
    nested.parent.mkdir(parents=True)
    nested.write_text(Path(FAKE).read_text())
    nested.chmod(0o755)
    assert brush_run.find_brush() == str(nested)               # what “Get Brush” unpacks


def test_download_names():
    assert brush_run.release_asset("Windows", "AMD64").endswith("windows-msvc.zip")
    assert brush_run.release_asset("Linux", "x86_64").endswith("linux-gnu.tar.xz")
    assert brush_run.release_asset("Darwin", "arm64").endswith("apple-darwin.tar.xz")
    with pytest.raises(brush_run.BrushError):
        brush_run.release_asset("Linux", "aarch64")


def test_finds_a_brush_built_from_its_code():
    """The newest Brush, built from its code, is a program called brush-cli."""
    built = brush_run.BRUSH_DIR / "brush" / "target" / "release" / "brush-cli"
    built.parent.mkdir(parents=True)
    built.write_text(Path(FAKE).read_text())
    built.chmod(0o755)
    assert brush_run.find_brush() == str(built)


def test_brush_can_start_from_alignners_own_splats(tmp_path):
    import numpy as np
    props = ["x", "y", "z", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2",
             "rot_0", "rot_1", "rot_2", "rot_3"]
    n = 1000
    d = np.zeros((n, len(props)), np.float32)
    d[:, :3] = np.random.default_rng(1).normal(size=(n, 3)); d[:, 6] = 2.0; d[:, 7:10] = -3.0; d[:, 10] = 1
    head = "ply\nformat binary_little_endian 1.0\nelement vertex %d\n" % n + \
        "".join(f"property float {p}\n" for p in props) + "end_header\n"
    src = tmp_path / "alignner_splats.ply"; src.write_bytes(head.encode() + d.tobytes())
    out = tmp_path / "start.ply"
    assert brush_run.start_from_splats(str(src), str(out), keep=100) == 100
    raw = out.read_bytes(); body = raw[raw.index(b"end_header\n") + 11:]
    got = np.frombuffer(body, np.float32).reshape(100, len(props))
    assert b"element vertex 100" in raw
    assert np.allclose(got[:, 7], -3.0 + 0.5 * np.log(10), atol=1e-5)   # grown to cover the same surface
    # and the staged folder holds only that one starting cloud
    exp = tmp_path / "exp"; (exp / "images").mkdir(parents=True); (exp / "sparse" / "0").mkdir(parents=True)
    (exp / "sparse_points.ply").write_text("x")
    data = brush_run.stage(str(exp), str(tmp_path / "run"), start_ply=str(src))
    assert sorted(p.name for p in data.glob("*.ply")) == ["start.ply"]


def test_every_brush_setting_is_offered_and_only_changes_are_passed(monkeypatch):
    info = brush_run.inspect(FAKE)
    opts = {o.flag: o for o in brush_run.options(info)}
    assert set(opts) == {"--sh-degree", "--max-splats", "--lr-mean", "--lr-mean-end", "--lr-scale",
                         "--lr-scale-end"}                          # Alignner's own controls aren't offered twice
    assert opts["--sh-degree"].default == "3" and opts["--sh-degree"].group == "Model Options"
    args = brush_run.changed_args(list(opts.values()), {"--sh-degree": "3", "--max-splats": "500000", "--nope": "1"})
    assert args == ["--max-splats", "500000"]


def test_brushs_window_can_be_watched_and_stays_open(tmp_path, monkeypatch):
    rec = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    exp = make_export(tmp_path)
    t0 = time.time()
    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=2000, poll=0.01, viewer=True,
                        extra=["--sh-degree", "1"])
    assert time.time() - t0 < 20                                    # doesn't wait for the window to be closed
    assert Path(r.ply).exists() and r.steps == 2000
    a = json.loads(rec.read_text())["args"]
    assert "--with-viewer" in a and a[a.index("--sh-degree") + 1] == "1"
    import subprocess
    left = subprocess.run(["pgrep", "-f", "fake_brush.py.*--with-viewer"], capture_output=True, text=True).stdout.split()
    assert left                                                     # the window was left open
    for pid in left:
        os.kill(int(pid), 15)


def test_opens_the_brush_app_itself_with_the_photos_ready(tmp_path, monkeypatch):
    rec = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    exp = make_export(tmp_path)
    z = brush_run.open_app(str(exp), str(tmp_path / "app"), exe=FAKE)
    import zipfile
    names = zipfile.ZipFile(z).namelist()
    assert "sparse/0/points3D.txt" in names and len([n for n in names if n.startswith("images/")]) == 10
    for _ in range(100):
        if rec.exists():
            break
        time.sleep(0.05)
    assert json.loads(rec.read_text())["args"] == []                 # just the app, set up by hand
    import subprocess
    subprocess.run(["pkill", "-f", "fake_brush.py$"])


def test_carrying_on_counts_on_from_the_step_reached(tmp_path, monkeypatch):
    """Continue: Brush gets the earlier splat as init.ply and counts on from its step (--start-iter), with its
    shrinking learning rates set to where a run planned for the new total would be, ending on Brush's usual end."""
    monkeypatch.setenv("FAKE_BRUSH_STYLE", "old")
    rec = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    exp = make_export(tmp_path)
    first = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=2000, poll=0.01)
    keep = tmp_path / "run" / "brush_splat_step2000.ply"
    keep.write_bytes(Path(first.ply).read_bytes())
    seen = []
    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=5000, poll=0.01,
                        resume_ply=str(keep), start_iter=2000, progress=lambda f, m: seen.append((f, m)))
    assert r.steps == 5000 and Path(r.ply).exists()
    got = json.loads(rec.read_text())
    a = got["args"]
    assert [f for f in got["files"] if f.endswith(".ply")] == ["init.ply"]   # the earlier splat, as it was
    assert a[a.index("--total-steps") + 1] == "5000" and a[a.index("--start-iter") + 1] == "2000"
    lr, end = float(a[a.index("--lr-mean") + 1]), float(a[a.index("--lr-mean-end") + 1])
    assert lr == pytest.approx(2e-5 * (1e-6 / 2e-5) ** (2000 / 5000), rel=1e-4)
    # Brush shrinks lr towards end over all 5,000 steps but runs 3,000 of them: it lands on 1e-6
    assert lr * (end / lr) ** (3000 / 5000) == pytest.approx(1e-6, rel=1e-4)
    assert float(a[a.index("--lr-scale") + 1]) < 1e-2
    fr = [f for f, _ in seen]
    assert fr == sorted(fr) and fr[-1] == 1.0
    assert "finished 5,000 steps" in seen[-1][1]
    assert keep.exists()                                                   # the earlier splat is kept


def test_a_rate_you_set_yourself_is_kept_when_carrying_on(tmp_path, monkeypatch):
    info = brush_run.inspect(FAKE)
    args = brush_run.resume_args(info, 1000, 3000, extra=["--lr-mean", "5e-5"])
    assert "--lr-mean" not in args and "--lr-scale" in args and args[:2] == ["--start-iter", "1000"]
    assert brush_run.resume_args(info, 3000, 3000) == [] and brush_run.resume_args(info, 0, 3000) == []


def test_carrying_on_with_a_brush_that_cant_count_on(tmp_path, monkeypatch):
    """Without --start-iter the extra steps run as a run of their own, still shown as the splat's whole count."""
    monkeypatch.setenv("FAKE_BRUSH_NO_RESUME", "1")
    rec = tmp_path / "record.json"
    monkeypatch.setenv("FAKE_BRUSH_RECORD", str(rec))
    exp = make_export(tmp_path)
    first = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=1000, poll=0.01)
    keep = tmp_path / "keep.ply"
    keep.write_bytes(Path(first.ply).read_bytes())
    r = brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=3000, poll=0.01,
                        resume_ply=str(keep), start_iter=1000)
    a = json.loads(rec.read_text())["args"]
    assert "--start-iter" not in a and a[a.index("--total-train-iters") + 1] == "2000"
    assert r.steps == 3000


def test_carrying_on_needs_more_steps(tmp_path):
    exp = make_export(tmp_path)
    keep = tmp_path / "keep.ply"
    keep.write_text("ply")
    with pytest.raises(brush_run.BrushError, match="more steps"):
        brush_run.train(str(exp), str(tmp_path / "run"), exe=FAKE, steps=2000, resume_ply=str(keep), start_iter=2000)


def test_a_folder_given_from_here_still_reaches_brush(tmp_path, monkeypatch):
    """Brush runs in a folder of its own, so a path like "work/colmap" must be made whole first."""
    make_export(tmp_path)
    monkeypatch.chdir(tmp_path)
    seen = {}
    real = brush_run.build_command

    def spy(info, data, out, **kw):
        seen["data"] = data
        return real(info, data, out, **kw)
    monkeypatch.setattr(brush_run, "build_command", spy)
    r = brush_run.train("colmap", "run", exe=FAKE, steps=1000, poll=0.05)
    assert Path(seen["data"]).is_absolute() and Path(r.ply).exists()


def test_a_save_cut_short_is_not_taken_for_the_result(tmp_path):
    """Stop pressed while Brush is writing: the half-written file must not become the splat."""
    head = b"ply\nformat binary_little_endian 1.0\nelement vertex 3\nproperty float x\nproperty float y\nend_header\n"
    whole, half, bare = tmp_path / "a.ply", tmp_path / "b.ply", tmp_path / "c.ply"
    whole.write_bytes(head + b"\0" * 24); half.write_bytes(head + b"\0" * 10); bare.write_bytes(head[:40])
    assert brush_run._whole(whole)
    assert not brush_run._whole(half) and not brush_run._whole(bare) and not brush_run._whole(tmp_path / "none.ply")

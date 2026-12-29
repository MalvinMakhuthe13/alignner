"""Alignment in a separate process: same result as in-process, and Stop leaves nothing half-done."""
import hashlib
import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import align_job  # noqa: E402
from src.sfm import IncrementalSfM  # noqa: E402
from tests.synthetic_scene import make_scene  # noqa: E402


def pairs_hash(rec) -> str:
    h = hashlib.sha1()
    for p in sorted(rec.pairs, key=lambda p: (p.i, p.j)):
        h.update(np.array([p.i, p.j], np.int64).tobytes())
        h.update(np.ascontiguousarray(p.matches, np.int64).tobytes())
    return h.hexdigest()


def wait(job, timeout=600):
    t = time.time()
    while job.running() and time.time() - t < timeout:
        time.sleep(0.2)
    return job.outcome()


def test_subprocess_result_matches_in_process(tmp_path):
    paths, _, _ = make_scene(str(tmp_path / "photos"), n=8)
    ref = IncrementalSfM().run(paths)
    job = align_job.start(str(tmp_path / "job"), {"paths": paths, "sfm": {}})
    out = wait(job)
    assert out["state"] == "done", out
    got = out["rec"]
    got_stats, ref_stats = got.stats(), ref.stats()
    assert got_stats.keys() == ref_stats.keys()
    for key, ref_val in ref_stats.items():
        got_val = got_stats[key]
        if isinstance(ref_val, float) or isinstance(got_val, float):
            assert math.isclose(got_val, ref_val, rel_tol=1e-9, abs_tol=1e-9), (key, got_val, ref_val)
        else:
            assert got_val == ref_val, (key, got_val, ref_val)
    assert pairs_hash(got) == pairs_hash(ref)
    for a, b in zip(got.views, ref.views):
        assert (a.rvec is None) == (b.rvec is None)
        if a.rvec is not None:
            assert np.allclose(a.rvec, b.rvec, rtol=1e-9, atol=1e-9)
            assert np.allclose(a.tvec, b.tvec, rtol=1e-9, atol=1e-9)


def test_stop_ends_the_run_and_leaves_no_result(tmp_path):
    paths, _, _ = make_scene(str(tmp_path / "photos"), n=12)
    job = align_job.start(str(tmp_path / "job"), {"paths": paths, "sfm": {}})
    time.sleep(3.0)
    assert job.running()
    t = time.time()
    job.stop()
    assert time.time() - t < 10
    assert not job.running()
    assert job.outcome()["state"] == "stopped"
    assert not (Path(job.job_dir) / "result.pkl").exists()


def test_failure_is_reported_not_finished(tmp_path):
    job = align_job.start(str(tmp_path / "job"), {"paths": [], "sfm": {}})
    out = wait(job, 120)
    assert out["state"] == "failed"
    assert not (Path(job.job_dir) / "result.pkl").exists()

"""Worker pools don't start more threads inside OpenCV and OpenBLAS."""
import os, subprocess, sys
from pathlib import Path

import cv2
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src import cpu_threads as ct  # noqa: E402


@pytest.fixture(autouse=True)
def clean(monkeypatch):
    monkeypatch.delenv("ALIGNNER_THREADS", raising=False)
    monkeypatch.delenv("ALIGNNER_NESTED_THREADS", raising=False)
    before = cv2.getNumThreads()
    cv2.setNumThreads(4)
    yield
    cv2.setNumThreads(before)


def test_pool_limits_and_restores():
    blas = [g() for g, _ in ct._blas_libs()]
    with ct.WorkerPool(max_workers=3) as ex:
        assert list(ex.map(lambda _: cv2.getNumThreads(), range(3))) == [1, 1, 1]
        assert all(g() == 1 for g, _ in ct._blas_libs())
        with ct.WorkerPool(max_workers=2):
            assert cv2.getNumThreads() == 1
        assert cv2.getNumThreads() == 1
    assert cv2.getNumThreads() == 4
    assert [g() for g, _ in ct._blas_libs()] == blas


def test_restored_after_an_error():
    with pytest.raises(ValueError):
        with ct.WorkerPool(max_workers=2) as ex:
            list(ex.map(int, ["x"]))
    assert cv2.getNumThreads() == 4


def test_one_worker_and_opt_out_change_nothing(monkeypatch):
    with ct.WorkerPool(max_workers=1):
        assert cv2.getNumThreads() == 4
    monkeypatch.setenv("ALIGNNER_NESTED_THREADS", "1")
    with ct.WorkerPool(max_workers=3):
        assert cv2.getNumThreads() == 4


def test_override(monkeypatch):
    monkeypatch.setenv("ALIGNNER_THREADS", "2")
    with ct.WorkerPool(max_workers=6) as ex:
        assert ex._max_workers == 2
    ct.apply_override()
    assert cv2.getNumThreads() == 2
    monkeypatch.setenv("ALIGNNER_THREADS", "lots")
    assert ct.override() == 0


def test_env_is_set_before_numpy():
    env = {k: v for k, v in os.environ.items() if k not in ct.ENV_VARS and not k.startswith("ALIGNNER_")}
    env["MKL_NUM_THREADS"] = "3"
    code = "import os, src; print(*[os.environ[k] for k in src.cpu_threads.ENV_VARS])"
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, env=env, capture_output=True, text=True).stdout.split()
    assert out[0] == out[1] == str(ct.physical_cores()) and out[2] == "3"
    assert 1 <= ct.physical_cores() <= (os.cpu_count() or 2)

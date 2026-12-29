"""Projection with the compiled helper is bit-identical to numpy."""
import os, sys, time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import dense as D  # noqa: E402


def _cams():
    R = cv2.Rodrigues(np.array([0.2, -0.1, 0.05]))[0]
    t = np.array([0.1, -0.2, 0.3])
    K = np.array([[900.0, 0, 320], [0, 910.0, 240], [0, 0, 1]])
    return R, t, K


def test_native_projection_is_bit_identical():
    rng = np.random.default_rng(1)
    R, t, K = _cams()
    for n in (10, 5000, 60000):
        X = rng.normal(size=(n, 3)) * 0.5 + np.array([0, 0, 4.0])
        X[: n // 50, 2] = -3.0                      # behind the camera
        X[n // 50: n // 40] = np.nan                # invalid points
        for D_ in (np.array([0.0, 0.0]), np.array([0.0002, 0.0]), np.array([-0.12, 0.03])):
            ref = D._project_numpy(X, R, t, K, D_)
            got = D._project(X, R, t, K, D_)
            for a, b in zip(ref, got):
                assert np.array_equal(a, b, equal_nan=True)
    # the helper, when a compiler is present, must have been used for the big arrays
    if D._proj_finish_lib() is not None:
        assert D._PROJ_FINISH not in (None, False)


def test_native_projection_disabled_falls_back(monkeypatch):
    monkeypatch.setenv("ALIGNNER_NO_NATIVE_PROJ", "1")
    D._PROJ_FINISH = None
    try:
        assert D._proj_finish_lib() is None
        rng = np.random.default_rng(2)
        R, t, K = _cams()
        X = rng.normal(size=(20000, 3)) + np.array([0, 0, 5.0])
        Dd = np.array([-0.1, 0.02])
        for a, b in zip(D._project_numpy(X, R, t, K, Dd), D._project(X, R, t, K, Dd)):
            assert np.array_equal(a, b)
    finally:
        D._PROJ_FINISH = None




def _fresh(monkeypatch, tmp_path):
    monkeypatch.delenv("ALIGNNER_NO_NATIVE_PROJ", raising=False)
    monkeypatch.setattr(D, "_proj_cache_dirs", lambda: [str(tmp_path / "cache")])
    D._PROJ_FINISH = None


def _same_as_numpy():
    rng = np.random.default_rng(4)
    R, t, K = _cams()
    X = rng.normal(size=(30000, 3)) + np.array([0, 0, 5.0])
    Dd = np.array([-0.1, 0.02])
    return all(np.array_equal(a, b) for a, b in zip(D._project_numpy(X, R, t, K, Dd), D._project(X, R, t, K, Dd)))


def test_no_compiler_falls_back_silently(monkeypatch, tmp_path, capsys):
    _fresh(monkeypatch, tmp_path)
    monkeypatch.setattr(D, "_proj_compiler", lambda: None)
    try:
        assert D._proj_finish_lib() is None
        assert _same_as_numpy()
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
    finally:
        D._PROJ_FINISH = None


def test_failing_compiler_falls_back_silently(monkeypatch, tmp_path, capsys):
    _fresh(monkeypatch, tmp_path)
    monkeypatch.setattr(D, "_proj_compiler", lambda: "/nonexistent/alignner-cc")
    try:
        assert D._proj_finish_lib() is None
        assert _same_as_numpy()
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
        cache = tmp_path / "cache"
        assert not cache.exists() or not list(cache.glob("*.tmp"))
    finally:
        D._PROJ_FINISH = None


def test_compiler_error_falls_back_silently(monkeypatch, tmp_path, capsys):
    _fresh(monkeypatch, tmp_path)
    bad = tmp_path / "badcc"
    bad.write_text("#!/bin/sh\necho 'error: something scary' >&2\nexit 1\n")
    bad.chmod(0o755)
    monkeypatch.setattr(D, "_proj_compiler", lambda: str(bad))
    try:
        assert D._proj_finish_lib() is None
        assert _same_as_numpy()
        out = capsys.readouterr()
        assert out.out == "" and out.err == ""
    finally:
        D._PROJ_FINISH = None


def test_unwritable_cache_falls_back(monkeypatch, tmp_path):
    _fresh(monkeypatch, tmp_path)
    blocker = tmp_path / "file"
    blocker.write_text("x")
    monkeypatch.setattr(D, "_proj_cache_dirs", lambda: [str(blocker / "cache")])
    try:
        lib = D._proj_finish_lib()
        assert _same_as_numpy()
        if D._proj_compiler() is None:
            assert lib is None
    finally:
        D._PROJ_FINISH = None


def test_compiled_library_is_cached_in_user_cache(monkeypatch, tmp_path):
    if D._proj_compiler() is None:
        return
    _fresh(monkeypatch, tmp_path)
    try:
        assert D._proj_finish_lib() is not None
        libs = list((tmp_path / "cache").glob("proj_finish_*"))
        assert len(libs) == 1
        D._PROJ_FINISH = None
        monkeypatch.setattr(D, "_proj_compiler", lambda: None)   # second load must reuse the cached library
        assert D._proj_finish_lib() is not None
        assert _same_as_numpy()
    finally:
        D._PROJ_FINISH = None

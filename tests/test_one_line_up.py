"""The line-up's wide-angle retry shows as one run: "Done" once, the second try labelled."""
import sys
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import IncrementalSfM  # noqa: E402


def _fake_rec(placed, of):
    views = [SimpleNamespace(registered=i < placed) for i in range(of)]
    stats = {"registered": placed, "images": of, "points": 100 * placed, "mean_reprojection_error_px": 0.3}
    return SimpleNamespace(views=views, registered_views=views[:placed], log=[], stats=lambda: stats)


def _run_with(monkeypatch, tries, n=23):
    """tries: what each pass places (None = it fails). Returns (progress messages, result, passes run)."""
    calls = []

    def fake_run(self, paths):
        calls.append(self.affine)
        placed = tries[len(calls) - 1]
        self._p(0.01, f"Features 1/{n}")
        self._p(0.5, f"Registered {placed or 0}/{n} images")
        if placed is None:
            raise ValueError("no start pair")
        rec = _fake_rec(placed, n)
        self._p(1.0, self._done_message(rec))
        return rec

    monkeypatch.setattr(IncrementalSfM, "_run", fake_run)
    seen = []
    # rescue off: with it, photos left out were already looked at closely in the first try, so the
    # whole second try only comes when fewer than half were placed
    rec = IncrementalSfM(rescue=False, progress=lambda f, m: seen.append((f, m))).run([f"f{i}.jpg" for i in range(n)])
    return seen, rec, calls


def test_all_placed_is_one_try_and_one_done(monkeypatch):
    seen, rec, calls = _run_with(monkeypatch, [23])
    assert calls == [False]
    assert [m for _, m in seen if m.startswith("Done")] == ["Done: 23/23 images, 2300 points, 0.30px mean error"]


def test_retry_says_so_and_done_comes_once(monkeypatch):
    seen, rec, calls = _run_with(monkeypatch, [20, 20])
    assert calls == [False, True]                       # the second try still runs, with wide-angle features
    msgs = [m for _, m in seen]
    dones = [m for m in msgs if "Done" in m]
    assert dones == ["Done: 20/23 images, 2000 points, 0.30px mean error · kept the first try"]
    assert msgs[-1] == dones[0]                         # nothing comes after "Done"
    i = next(i for i, m in enumerate(msgs) if m.startswith("Only 20 of 23"))
    assert "try 2 of 2" in msgs[i]
    assert all(m.startswith("Try 2 of 2 · ") for m in msgs[i + 1:-1])
    assert all(not m.startswith("Try 2") for m in msgs[:i])
    assert rec.registered_views and len(rec.registered_views) == 20
    assert "kept the first try" in rec.log[0]


def test_retry_that_places_more_is_kept(monkeypatch):
    seen, rec, _ = _run_with(monkeypatch, [20, 22])
    assert len(rec.registered_views) == 22
    assert seen[-1][1].endswith("· from the wide-angle try") and seen[-1][1].startswith("Done: 22/23")
    assert sum("Done" in m for _, m in seen) == 1


def test_no_start_pair_then_retry(monkeypatch):
    seen, rec, _ = _run_with(monkeypatch, [None, 21])
    assert len(rec.registered_views) == 21
    assert any(m.startswith("No pair of photos to start from") for _, m in seen)
    assert sum("Done" in m for _, m in seen) == 1


def test_failed_retry_keeps_first(monkeypatch):
    seen, rec, _ = _run_with(monkeypatch, [20, None])
    assert len(rec.registered_views) == 20
    assert seen[-1][1].endswith("kept the first try")
    assert sum("Done" in m for _, m in seen) == 1

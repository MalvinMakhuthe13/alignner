"""Pairs that disagree with the way round the subject are left out.

Real case: a car shot all round. A front wheel on the left side matched a rear wheel on the
right side, and paving bricks matched other bricks, with hundreds of matches each, so those
pairs passed every check made on the pair alone. Going round the photos by the strongest
pairs gives each photo a direction; a pair that says two photos face very differently from
what that loop says is a look-alike and is dropped. Pairs where everything matched lies on
one flat surface (a floor, a wall) can fit two different turns, so either one is accepted."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.sfm import Camera, IncrementalSfM, TwoViewGeometry, View  # noqa: E402

W, H, F = 1200, 900, 1000.0
CAMS = {0: Camera(0, W, H, F, W / 2, H / 2)}


def _rot_y(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def _rot_x(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def _ring(n):
    """Photos all round the subject: photo k faces it from 360/n·k degrees."""
    return [_rot_y(2 * np.pi * k / n) for k in range(n)]


def _pair(world, i, j, inliers, wrong=None, h_ratio=0.4, alt=None):
    R = world[j] @ world[i].T                            # x_j ~ R x_i
    if wrong is not None:
        R = wrong @ R
    return TwoViewGeometry(i, j, np.zeros((inliers, 2), int), inliers, h_ratio, R, alt)


def test_a_pair_across_the_subject_that_disagrees_with_the_loop_is_dropped():
    world = _ring(8)
    pairs = [_pair(world, k, (k + 1) % 8, 900) for k in range(8)]
    pairs += [_pair(world, k, (k + 2) % 8, 500) for k in range(8)]
    # front-left wheel matched to rear-right wheel: strong, but the turn is wrong
    pairs.append(_pair(world, 1, 5, 450, wrong=_rot_y(np.radians(150))))
    kept = {(g.i, g.j) for g in IncrementalSfM()._loop_check(pairs)}
    assert (1, 5) not in kept
    assert len(kept) == len(pairs) - 1                   # every true pair stays


def test_flat_pairs_whose_turn_from_the_matches_is_the_wrong_one_are_kept():
    world = _ring(8)
    pairs = [_pair(world, k, (k + 1) % 8, 900) for k in range(8)]
    good = [world[(k + 2) % 8] @ world[k].T for k in range(8)]
    # everything matched lies on the floor: the turn read from the matches is off,
    # but the floor's other reading is the true one
    flat = [_pair(world, k, (k + 2) % 8, 2000, wrong=_rot_x(np.radians(110)), h_ratio=1.0,
                  alt=[good[k] @ _rot_x(np.radians(40)), good[k]]) for k in range(8)]
    kept = {(g.i, g.j) for g in IncrementalSfM()._loop_check(pairs + flat)}
    assert len(kept) == 16
    # the flat pairs are strongest, but don't decide the loop: the bad one is still found
    bad = _pair(world, 0, 4, 450, wrong=_rot_y(np.radians(120)))
    kept = {(g.i, g.j) for g in IncrementalSfM()._loop_check(pairs + flat + [bad])}
    assert (0, 4) not in kept and len(kept) == 16


def test_a_real_pair_reports_its_turn():
    rng = np.random.default_rng(6)
    X = rng.uniform([-2, -1.5, 5], [2, 1.5, 9], (200, 3))
    Rt, t = _rot_y(0.3), np.array([-2.0, 0, 0.3])

    def project(R, tt):
        x = (R @ X.T).T + tt
        return np.c_[F * x[:, 0] / x[:, 2] + W / 2, F * x[:, 1] / x[:, 2] + H / 2]

    a, b = project(np.eye(3), np.zeros(3)), project(Rt, t)
    z = np.zeros((200, 128), np.float32)
    c = np.zeros((200, 3), np.uint8)
    views = [View(0, "a.jpg", 0, a, z, c), View(1, "b.jpg", 0, b, z.copy(), c.copy())]
    g = IncrementalSfM()._verify_pair(CAMS, views, 0, 1, np.c_[np.arange(200), np.arange(200)])
    assert g is not None and g.R is not None
    err = g.R @ Rt.T
    assert np.degrees(np.arccos(np.clip((np.trace(err) - 1) / 2, -1, 1))) < 2


def test_a_far_off_lens_guess_does_not_throw_out_good_pairs_all_round():
    """Shot all round with no lens info: the first focal guess is 40% too long, which makes
    every turn read a bit short. Round the whole loop that adds up, so the check retries
    with other lens guesses before it calls a pair a look-alike."""
    rng = np.random.default_rng(7)
    n, f_true = 12, 800.0
    X = rng.uniform([-1.5, -1, -1.5], [1.5, 1, 1.5], (400, 3))
    Rs, ts, pts = [], [], []
    for k in range(n):
        R = _rot_y(-2 * np.pi * k / n)
        t = np.array([0, 0, 6.0])
        x = (R @ X.T).T + t
        Rs.append(R); ts.append(t)
        pts.append(np.c_[f_true * x[:, 0] / x[:, 2] + W / 2, f_true * x[:, 1] / x[:, 2] + H / 2])
    cams = {0: Camera(0, W, H, 1.4 * f_true, W / 2, H / 2)}
    z = np.zeros((len(X), 128), np.float32)
    c = np.zeros((len(X), 3), np.uint8)
    views = [View(k, f"{k}.jpg", 0, pts[k], z.copy(), c.copy()) for k in range(n)]
    s = IncrementalSfM()
    s.log = []
    m = np.c_[np.arange(len(X)), np.arange(len(X))]
    pairs = []
    for k in range(n):
        for step in (1, 2, 3):
            g = s._verify_pair(cams, views, k, (k + step) % n, m)
            if g is not None:
                pairs.append(g)
    assert len(pairs) >= 3 * n - 2
    kept = s._loop_check(pairs, cams, views)
    assert len(kept) == len(pairs)


def _deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def test_once_the_lens_is_found_every_pair_is_read_again_with_it():
    """Phone photos (and screenshots of them) carry no lens data and are far wider than the
    first guess of 1.2x the long side. Read with that guess, every turn between photos
    comes out bent, so true pairs between far-apart photos were thrown out and the left side
    of a car could be stacked on the rear. After the focal search finds the lens, each pair's
    turn is read again with it and the way-round check is redone."""
    rng = np.random.default_rng(8)
    n, f_true = 12, 0.7 * W
    X = rng.uniform([-1.5, -1, -1.5], [1.5, 1, 1.5], (400, 3))
    world, pts = [], []
    for k in range(n):
        R = _rot_y(-2 * np.pi * k / n)
        x = (R @ X.T).T + np.array([0, 0, 6.0])
        world.append(R)
        pts.append(np.c_[f_true * x[:, 0] / x[:, 2] + W / 2, f_true * x[:, 1] / x[:, 2] + H / 2])
    cams = {0: Camera(0, W, H, 1.2 * W, W / 2, H / 2)}           # the first guess: 1.7x too long
    z = np.zeros((len(X), 128), np.float32)
    c = np.zeros((len(X), 3), np.uint8)
    views = [View(k, f"{k}.jpg", 0, pts[k], z.copy(), c.copy()) for k in range(n)]
    s = IncrementalSfM()
    s.log = []
    m = np.c_[np.arange(len(X)), np.arange(len(X))]
    pairs = [g for k in range(n) for step in (1, 2, 3)
             if (g := s._verify_pair(cams, views, k, (k + step) % n, m)) is not None]
    s._verified = list(pairs)

    def worst():
        return max(_deg(g.R @ (world[g.j] @ world[g.i].T).T) for g in pairs)

    assert worst() > 8                                         # bent by the wrong lens
    assert not IncrementalSfM._lens_moved({0: 1.2 * W}, {0: Camera(0, W, H, 1.1 * W, W / 2, H / 2)})
    cams[0].f = f_true                                          # what the focal search finds
    assert IncrementalSfM._lens_moved({0: 1.2 * W}, cams)
    kept = s._recheck_pairs(cams, views)
    assert worst() < 2                                          # read again: true turns
    assert len(kept) == len(pairs)
    assert any("lens guess was off" in line for line in s.log)

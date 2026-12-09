# Track investigation scripts

Scripts written while investigating how Alignner joins feature matches into
tracks (conflicting merges, duplicate affine features, local neighbour
rankings). The outcome is in `src/sfm.py` (conflict-aware `build_tracks`) and
`src/track_diagnostics.py`.

They are research tools, not part of the app. Run them from the repository
root so `src` can be imported, for example:

    PYTHONPATH=. python research/track-investigation/bench_track_preflight.py

To record diagnostics for your own photos, use the app's **Save matching
diagnostics** switch, or:

    python align.py photos/ out/ --diagnostics out/diagnostics

Output folders (`results/`, `diagnostics/`) are ignored by git.

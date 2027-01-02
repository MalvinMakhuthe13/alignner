"""Opt-in view-dependent colour is forwarded without changing the default behaviour."""
from src import splat_make


def test_splats_from_export_forwards_explicit_view_colour(monkeypatch):
    calls = []

    def fake_pipeline(*args):
        calls.append(args)
        return {"xyz": []}, {"view_colour": args[16]}

    monkeypatch.setattr(splat_make, "_splats_from_export", fake_pipeline)
    splat_make.splats_from_export("scene", view_colour=True)
    assert calls[-1][16] is True

    splat_make.splats_from_export("scene")
    assert calls[-1][16] is None

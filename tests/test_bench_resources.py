"""Benchmark harness records peak process RAM and normalizes runtime evidence."""
import json

from src import bench


def test_bench_run_attaches_peak_ram_elapsed_and_declared_budget(tmp_path, monkeypatch):
    class FakeMeter:
        def __init__(self):
            pass

        def start(self):
            pass

        def stop(self):
            return 1.25

    monkeypatch.setattr(bench, "_PeakMemory", FakeMeter)
    monkeypatch.setitem(bench.KINDS, "fake_memory", lambda *args: {
        "seconds": 12.5,
        "exports": {"colmap": True, "gaussian_ply": True, "verified_round_trip": True},
    })
    spec = {"sets": [{
        "name": "small", "kind": "fake_memory", "performance": {"ram_budget_gb": 2.0}
    }]}
    path = tmp_path / "bench.json"
    path.write_text(json.dumps(spec))
    result = bench.run(str(path), str(tmp_path / "out"))
    row = result.results["small"]
    assert row["peak_ram_gb"] == 1.25
    assert row["elapsed_seconds"] == 12.5
    assert row["ram_budget_gb"] == 2.0
    assert row["exports"]["report"] is True
    assert row["quality_gate"]["overall"] == "incomplete"
    assert row["quality_gate"]["checks"][4]["status"] == "pass"
    assert row["quality_gate"]["checks"][5]["status"] == "pass"
    assert "Quality gate: incomplete" in (tmp_path / "out" / "results.md").read_text()
    assert (tmp_path / "out" / "results.json").is_file()
    assert (tmp_path / "out" / "results.md").is_file()


def test_peak_memory_sampler_returns_a_positive_measurement():
    meter = bench._PeakMemory(interval=0.01)
    meter.start()
    allocation = bytearray(2_000_000)
    measured = meter.stop()
    assert measured is not None and measured > 0
    assert len(allocation) == 2_000_000


def test_compare_includes_elapsed_time_and_skips_failed_live_solves():
    rows = bench.compare(
        {"ok": {"elapsed_seconds": 8.0, "peak_ram_gb": 2.0},
         "failed": {"solve_ok": False, "elapsed_seconds": 1.0, "peak_ram_gb": 1.0}},
        {"ok": {"elapsed_seconds": 10.0, "peak_ram_gb": 2.5},
         "failed": {"elapsed_seconds": 2.0, "peak_ram_gb": 2.0}},
    )
    assert any(row["set"] == "ok" and row["metric"] == "elapsed_seconds"
               and row["verdict"] == "faster" for row in rows)
    assert not any(row["set"] == "failed" for row in rows)


def test_bench_reads_only_explicit_measured_scale_uncertainty(tmp_path):
    from src.splat_measure import ScaleRecord

    assert bench._scale_uncertainty({}, tmp_path) is None
    sidecar = tmp_path / "scale.json"
    sidecar.write_text(json.dumps(ScaleRecord(
        scaled=True, source="sheet", uncertainty_rel=0.018
    ).as_dict()))
    assert bench._scale_uncertainty({"scale_record": "scale.json"}, tmp_path) == 0.018
    assert bench._scale_uncertainty({"scale_folder": "."}, tmp_path) is None

"""Every src module imports. Catches a missing file after a partial merge."""
import importlib
import pkgutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def test_every_src_module_imports():
    import src
    failed = []
    for info in pkgutil.iter_modules(src.__path__, prefix="src."):
        try:
            importlib.import_module(info.name)
        except Exception as e:  # noqa: BLE001 — collect every failure, then report
            failed.append(f"{info.name}: {type(e).__name__}: {e}")
    assert not failed, "src modules that failed to import:\n" + "\n".join(failed)


def test_align_job_imports():
    import src.align_job as job
    assert callable(job.start) and callable(job.child_main)

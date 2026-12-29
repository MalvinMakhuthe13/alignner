"""Run the alignment in a separate process, so the Streamlit UI stays responsive and a run can be stopped.

The UI starts `python -m src.align_job <job folder>`. The job folder holds `job.json`
(inputs and settings, plain data, so it works with Windows spawn). The child writes
`progress.json` as it goes and, only when the alignment finished, `result.pkl` and then
`done.json`. A stopped or failed run never leaves a result that could be taken as finished.
The command line (align.py) does not use this module.
"""
from __future__ import annotations

import json
import os
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]


def _write_json(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data))
    os.replace(tmp, path)


def _read_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(path.read_text())
    except Exception:  # noqa: BLE001 - missing or half-written
        return None


def _lower_own_priority() -> None:
    """Run below normal priority so the UI and the rest of the PC stay responsive.

    src/hw_profile.py was left out when PR #99 was merged (superseded by src/hw_tier.py), and
    importing it here made every alignment started from the app end at once with
    "the alignment process ended unexpectedly (code 1)". It is used when present; otherwise
    the process lowers its own priority (Windows already starts it below normal, see pc_guard)."""
    try:
        from src import hw_profile  # type: ignore[attr-defined]
        if hw_profile.get_settings().lower_priority:
            hw_profile.lower_process_priority()
            return
    except Exception:  # noqa: BLE001 - optional module; never stop an alignment over priority
        pass
    if os.name != "nt":
        try:
            os.setpriority(os.PRIO_PROCESS, 0, 10)
        except (OSError, AttributeError):
            pass


def child_main(job_dir: str) -> int:
    job = Path(job_dir)
    with open(job / "job.pkl", "rb") as f:
        spec = pickle.load(f)
    _lower_own_priority()

    def prog(f, m):
        _write_json(job / "progress.json", {"fraction": float(f), "message": str(m), "time": time.time()})

    try:
        from src.sfm import IncrementalSfM
        paths = list(spec["paths"])
        kw = dict(spec.get("sfm", {}))
        sfm = IncrementalSfM(progress=prog, **kw)
        info = {}
        of = spec.get("object_first")
        if of:
            from src.object_first import contact_sheet, object_first
            cut_dir = Path(of["cut_dir"])
            shutil.rmtree(cut_dir, ignore_errors=True)
            res = object_first(paths, str(cut_dir), boxes=of.get("boxes") or None, fixed=of.get("fixed") or None,
                               progress=lambda f, m: prog(0.5 * f, "Finding the object: " + m))
            contact_sheet(res, str(cut_dir / "_cutouts.jpg"))
            info["object_first"] = {"summary": res.summary(), "sheet": str(cut_dir / "_cutouts.jpg"),
                                    "missing": list(res.missing)}
            paths = list(res.paths)
            sfm._progress = lambda f, m: prog(0.5 + 0.5 * f, m)
        if not paths:
            raise ValueError("Nothing to align.")
        rec = sfm.run(paths)
        tmp = job / "result.pkl.tmp"
        with open(tmp, "wb") as f:
            pickle.dump(rec, f, protocol=pickle.HIGHEST_PROTOCOL)
        os.replace(tmp, job / "result.pkl")
        _write_json(job / "done.json", {"ok": True, "info": info})
        return 0
    except ValueError as e:
        _write_json(job / "done.json", {"ok": False, "error": str(e), "kind": "ValueError"})
        return 1
    except Exception as e:  # noqa: BLE001
        _write_json(job / "done.json", {"ok": False, "error": f"{type(e).__name__}: {e}", "kind": "error"})
        return 1


class AlignJob:
    """A running alignment process, kept in the Streamlit session between reruns."""

    def __init__(self, job_dir: str, proc: "subprocess.Popen"):
        self.job_dir = str(job_dir)
        self.proc = proc
        self.stopped = False

    @property
    def job(self) -> Path:
        return Path(self.job_dir)

    def running(self) -> bool:
        return self.proc.poll() is None

    def progress(self) -> tuple:
        p = _read_json(self.job / "progress.json") or {}
        return float(p.get("fraction", 0.0)), str(p.get("message", "Starting…"))

    def stop(self, timeout: float = 5.0) -> None:
        """End the run. Terminate, then kill if it is still there after timeout."""
        self.stopped = True
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                try:
                    self.proc.wait(timeout)
                except subprocess.TimeoutExpired:
                    pass
        for name in ("result.pkl", "result.pkl.tmp"):
            try:
                (self.job / name).unlink()
            except OSError:
                pass

    def outcome(self) -> Optional[dict]:
        """None while running. Else {"state": "done"|"stopped"|"failed", ...}."""
        if self.running():
            return None
        if self.stopped:
            return {"state": "stopped"}
        done = _read_json(self.job / "done.json")
        if done and done.get("ok") and (self.job / "result.pkl").exists() and self.proc.returncode == 0:
            try:
                with open(self.job / "result.pkl", "rb") as f:
                    rec = pickle.load(f)
            except Exception as e:  # noqa: BLE001
                return {"state": "failed", "error": f"could not read the result: {e}", "kind": "error"}
            return {"state": "done", "rec": rec, "info": done.get("info", {})}
        if done and not done.get("ok"):
            return {"state": "failed", "error": done.get("error", "alignment failed"), "kind": done.get("kind")}
        return {"state": "failed", "error": f"the alignment process ended unexpectedly (code {self.proc.returncode})",
                "kind": "crash"}


def start(job_dir: str, spec: dict) -> AlignJob:
    """Start an alignment in its own process, at below-normal priority."""
    from src import pc_guard
    job = Path(job_dir)
    shutil.rmtree(job, ignore_errors=True)
    job.mkdir(parents=True, exist_ok=True)
    with open(job / "job.pkl", "wb") as f:
        pickle.dump(spec, f, protocol=pickle.HIGHEST_PROTOCOL)
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    kw = pc_guard.start_kwargs()
    proc = subprocess.Popen([sys.executable, "-m", "src.align_job", str(job)], cwd=str(ROOT), env=env,
                            stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
    try:
        from src import hw_profile
        if hw_profile.get_settings().lower_priority:
            pc_guard.step_back(proc.pid)
    except Exception:  # noqa: BLE001
        pass
    return AlignJob(str(job), proc)


if __name__ == "__main__":
    sys.exit(child_main(sys.argv[1]))

"""Regressions for defects found reviewing PR #115."""
import ast, re, shutil, subprocess, textwrap
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


def test_gpu_distortion_loss_asks_gsplat_for_depth():
    """Static contract check (gsplat needs CUDA): distloss=True needs a depth render_mode."""
    src = (ROOT / "src/splat_polish_gpu.py").read_text()
    calls = [n for n in ast.walk(ast.parse(src)) if isinstance(n, ast.Call)
             and getattr(n.func, "id", "") == "rasterization_2dgs"]
    assert len(calls) == 2  # separate RGB and ED passes avoid gsplat 1.5.3 packed-layout failure
    options = [{k.arg: k.value for k in call.keywords} for call in calls]
    rgb = next(kw for kw in options if kw["render_mode"].value == "RGB")
    ed = next(kw for kw in options if kw["render_mode"].value == "ED")
    assert rgb["distloss"].value is False
    assert ed["distloss"].value is True


def _node(code):
    if not shutil.which("node"):
        pytest.skip("node is not installed")
    subprocess.run(["node", "-e", code], check=True, timeout=30)


@pytest.mark.parametrize("status,sent", [(400, ["bad", "good"]), (413, ["bad", "good"]), (500, ["bad"])])
def test_builtin_page_rejected_photo_does_not_block_the_queue(status, sent):
    from src import capture_server
    src = (ROOT / "src/capture_server.py").read_text()
    pump = src[src.index("async function pump(){"):src.index("function enqueue(")]
    assert capture_server
    _node(f"""
    let sending=false,queue=[{{id:'bad',mode:'o'}},{{id:'good',mode:'o'}}],T='t';const seen=[];
    const msg=()=>{{}},counts=()=>{{}};
    const fetch=async u=>{{const id=u.split('id=')[1];seen.push(id);const s=id==='bad'?{status}:200;
      return {{ok:s===200,status:s,json:async()=>({{issues:[],index:0}})}}}};
    {pump}
    pump().then(()=>setTimeout(()=>{{if(JSON.stringify(seen)!=='{str(sent).replace(chr(39), chr(34)).replace(" ", "")}')
      {{console.error(seen);process.exit(1)}}}},50));
    """)


def test_photos_taken_before_pairing_join_the_first_session_only():
    html = (ROOT / "docs/capture/index.html").read_text()
    adopt = re.search(r"^async function adopt\(\).*$", html, re.M).group(0)
    assert "await adopt()" in html
    _node(f"""
    const TOKEN='new',rows=[{{session:null,sent:false}},{{session:'old',sent:false}}];
    const all=async()=>rows,put=async()=>{{}};
    {adopt}
    adopt().then(()=>{{if(rows[0].session!=='new'||rows[1].session!=='old')process.exit(1)}});
    """)


def test_replaced_floor_splats_are_not_counted_as_measured_geometry(monkeypatch, tmp_path):
    import src.splat_make as sm
    import src.splat_polish_gpu as gpu
    scene = SimpleNamespace(names=[f"{i}.jpg" for i in range(10)], xyz=np.zeros((5000, 3)),
                            rgb=np.zeros((5000, 3)), normals=None)
    got = {}
    monkeypatch.setattr(sm, "load_colmap", lambda folder: scene)
    monkeypatch.setattr(sm, "make_splats", lambda *a, **k: {"xyz": np.zeros((100, 3))})
    # 30 floor splats removed, 50 background splats appended
    monkeypatch.setattr(sm, "add_background", lambda *a, **k: ({"xyz": np.zeros((120, 3))}, {"added": 50}))

    def fake_gpu(scene, sp, train, **k):
        got.update(k)
        return sp, {}
    monkeypatch.setattr(gpu, "polish_gpu", fake_gpu)
    sm.splats_from_export(str(tmp_path), polish_steps=1, polish_backend="gpu", surroundings=True, clean=False)
    assert got["geometry_count"] == 70


def test_failure_half_way_through_mirroring_leaves_no_staging_folder(monkeypatch, tmp_path):
    import src.complete as cm
    from tests.test_complete import _car, _folder, _half_orbit
    P = _car(np.random.default_rng(3), 1200)
    root = _folder(str(tmp_path), P, np.full((len(P), 3), 150, np.uint8), _half_orbit())

    def fail(*a, **k):
        raise OSError("disk full")
    monkeypatch.setattr(cm, "_write_rgba", fail)
    with pytest.raises(OSError, match="disk full"):
        cm.fill_hidden_side(str(root), str(tmp_path / "out"))
    assert not (tmp_path / ".out.staging").exists()


def test_failed_final_solve_is_retried_three_times(monkeypatch, tmp_path):
    from src.live import LiveCapture
    live = LiveCapture(str(tmp_path))

    def fail(paths):
        raise RuntimeError("no overlap")
    monkeypatch.setattr(live._sfm, "run", fail)
    for expected in (False, False, True):
        live.solve(final=True)
        assert live._finalized is expected


@pytest.mark.parametrize("threads", [None, 1])
def test_cpu_refinement_runs_through_the_public_export_call(monkeypatch, tmp_path, threads):
    import src.splat_make as sm
    import src.splat_polish as cpu
    scene = SimpleNamespace(names=[f"{i}.jpg" for i in range(10)], xyz=np.zeros((500, 3)),
                            rgb=np.zeros((500, 3)), normals=None)
    monkeypatch.setattr(sm, "load_colmap", lambda folder: scene)
    monkeypatch.setattr(sm, "make_splats", lambda *a, **k: {"xyz": np.zeros((100, 3))})
    monkeypatch.setattr(cpu, "polish", lambda scene, sp, train, **k: sp)
    _, info = sm.splats_from_export(str(tmp_path), polish_steps=1, surroundings=False,
                                    clean=False, threads=threads)
    assert info["polish_backend"] == "CPU · Alignner"
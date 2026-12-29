"""Measure panel: pick on the dense cloud, set scale, save and export measurements."""
from __future__ import annotations

import base64
from pathlib import Path
from typing import Optional

import numpy as np
import streamlit as st

from . import pick_index as PI
from . import splat_measure as SM

_viewer = None


def _component(**kw):
    global _viewer
    if _viewer is None:
        import streamlit.components.v1 as components
        _viewer = components.declare_component(
            "splat_measure", path=str(Path(__file__).resolve().parents[1] / "components" / "splat_measure"))
    return _viewer(**kw)


def _cfg():
    try:
        from . import hw_adapt
        state = hw_adapt.get_state()
        return hw_adapt.choose(state["hw"], bench=state.get("bench"))
    except Exception:  # noqa: BLE001
        return {"tier": "cpu_mid", "pick_points": 80_000, "pick_snap_px": 14}


def current_scale() -> SM.ScaleRecord:
    ss = st.session_state
    raw = ss.get("scale_record")
    if isinstance(raw, SM.ScaleRecord):
        return raw
    if isinstance(raw, dict):
        return SM.ScaleRecord.from_dict(raw)
    folder = ss.get("out_dir")
    if folder and (Path(folder) / SM.SCALE_FILE).exists():
        rec = SM.load_scale(folder)
        ss["scale_record"] = rec.as_dict()
        return rec
    return SM.ScaleRecord()


def store_scale(record: SM.ScaleRecord) -> None:
    st.session_state["scale_record"] = record.as_dict()
    folder = st.session_state.get("out_dir")
    if folder and Path(folder).exists():
        SM.save_scale(folder, record)


def _cloud_for_pick(rec, dense, export_dir: Optional[Path]):
    if dense is not None and len(dense) > 0:
        normals = getattr(dense, "normals", None)
        if normals is None:
            try:
                from .dense import cloud_normals
                normals = cloud_normals(dense.points, rec)
                dense.normals = normals
            except Exception:  # noqa: BLE001
                normals = None
        return dense.points, normals, getattr(dense, "support", None), "dense"
    if export_dir is not None:
        ply = Path(export_dir) / "dense_points.ply"
        if ply.exists():
            from .splat_make import read_point_ply_full
            P, _, N = read_point_ply_full(str(ply))
            return P, N, None, "dense"
        splat = Path(export_dir) / "alignner_splats.ply"
        if splat.exists():
            from .splat_clean import read_splat_ply
            data, _ = read_splat_ply(str(splat))
            xyz = np.stack([data["x"], data["y"], data["z"]], 1)
            nrm = None
            if all(k in data.dtype.names for k in ("nx", "ny", "nz")):
                nrm = np.stack([data["nx"], data["ny"], data["nz"]], 1)
            return xyz, nrm, data["opacity"], "splat"
    if rec is not None and rec.points:
        P = np.array([t.xyz for t in rec.points], np.float64)
        return P, None, None, "sparse"
    return None, None, None, "none"


def _index(rec, dense, export_dir, cfg) -> Optional[PI.PickIndex]:
    P, N, W, source = _cloud_for_pick(rec, dense, export_dir)
    if P is None or len(P) == 0:
        return None
    budget = PI.pick_budget(cfg.get("tier"), cfg)
    key = (source, budget, len(P), tuple(np.round(P[0], 5)), tuple(np.round(P[-1], 5)))
    ss = st.session_state
    cached = ss.get("pick_index")
    if cached is not None and ss.get("pick_index_key") == key:
        return cached
    if source == "splat":
        idx = PI.index_from_splats(P, W, N, budget=budget)
    else:
        idx = PI.build_index(P, N, W, source=source, budget=budget)
    ss["pick_index"] = idx
    ss["pick_index_key"] = key
    return idx


def _up_axis(scale: SM.ScaleRecord) -> str:
    if scale.up_axis in ("y", "z"):
        return scale.up_axis
    log = " ".join(st.session_state.get("scene_log") or [])
    if "z-up" in log.lower() or "Z-up" in log:
        return "z"
    if "Levelled" in log:
        return "y" if "y-up" in log else "z"
    return "y"


HINTS = {
    "distance": "Click two points.",
    "polyline": "Click along the path, then Finish.",
    "height": "Click the lower point, then the upper point.",
    "angle": "Click one arm, the vertex, then the other arm.",
    "area": "Click the corners of the polygon, then Finish.",
    "bbox": "Click points on the object, then Finish.",
    "scale": "Click two points a known distance apart.",
}


def panel(rec, dense=None, export_dir=None, key: str = "scene") -> None:
    """Draw the measure tools. Safe to call from ④ Scene and ⑥ Make splats."""
    ss = st.session_state
    st.markdown("**Measure**")
    st.caption("Picks snap to the dense cloud (or splat centres if there is no dense cloud), "
               "not to fuzzy splat edges. Build the dense cloud first for the most accurate lengths.")
    cfg = _cfg()
    scale = current_scale()
    if not scale.scaled:
        st.warning(scale.banner())
    else:
        st.success(scale.banner())

    idx = _index(rec, dense, Path(export_dir) if export_dir else None, cfg)
    if idx is None:
        st.info("Align the photos, then build the dense cloud to measure.")
        return
    st.caption(f"Pick index: {len(idx):,} {idx.source} points · spacing {idx.spacing:.4g} model units · "
               f"{cfg.get('tier', 'cpu_mid')} budget {PI.pick_budget(cfg.get('tier'), cfg):,}.")

    units = st.radio("Units", ["Metric (mm / cm / m)", "Imperial (in / ft)"], horizontal=True, key=f"mu_sys_{key}")
    unit = st.selectbox("Show lengths in", list(SM.METRIC_UNITS if units.startswith("Metric") else SM.IMPERIAL_UNITS),
                        index=1 if units.startswith("Metric") else 0, key=f"mu_unit_{key}")
    mode = st.radio("Tool", ["distance", "polyline", "height", "angle", "area", "bbox", "scale"],
                    format_func=lambda m: {"distance": "Distance", "polyline": "Polyline", "height": "Height",
                                           "angle": "Angle", "area": "Area", "bbox": "Bounding box",
                                           "scale": "Set scale"}[m],
                    horizontal=True, key=f"mu_mode_{key}")

    picks = ss.setdefault(f"measure_picks_{key}", [])
    packed = idx.points.astype(np.float32).tobytes()
    ev = _component(xyz=base64.b64encode(packed).decode("ascii"), height=420, mode=mode,
                    scaled=bool(scale.scaled), unit=unit, snap_px=PI.snap_px(cfg),
                    picks=picks, saved=ss.get("measurements") or [], hint=HINTS[mode],
                    key=f"measure_view_{key}", default=None)

    last = ss.get(f"measure_ev_{key}")
    if ev and isinstance(ev, dict) and ev.get("id") and ev.get("id") != last:
        ss[f"measure_ev_{key}"] = ev["id"]
        hit = idx.snap_ray(ev["origin"], ev["dir"], snap_px=float(ev.get("snap_px") or PI.snap_px(cfg)),
                           focal=float(ev.get("focal") or 800))
        if hit is None:
            st.warning("No surface under that click. Turn the view and try a point on the object.")
        else:
            picks.append(hit.xyz.tolist())
            ss.setdefault(f"measure_sig_{key}", []).append(hit.uncertainty())
            ss[f"measure_picks_{key}"] = picks
            st.rerun()

    need = {"distance": 2, "height": 2, "angle": 3, "scale": 2}.get(mode)
    c1, c2, c3 = st.columns(3)
    if c1.button("Undo last pick", key=f"mu_undo_{key}", disabled=not picks):
        picks.pop()
        sigs = ss.get(f"measure_sig_{key}") or []
        if sigs:
            sigs.pop()
        st.rerun()
    if c2.button("Clear picks", key=f"mu_clear_{key}", disabled=not picks):
        ss[f"measure_picks_{key}"] = []
        ss[f"measure_sig_{key}"] = []
        st.rerun()
    finish = c3.button("Finish", key=f"mu_fin_{key}",
                       disabled=len(picks) < (need or 2))

    if picks:
        st.caption(f"{len(picks)} pick{'s' if len(picks) != 1 else ''} · " + HINTS[mode])

    if mode == "scale" and len(picks) >= 2:
        known = st.number_input("Known distance between the two picks", 0.0, 1_000_000.0, 10.0, 0.1,
                                key=f"mu_known_{key}")
        ku = st.selectbox("Known distance unit", list(SM.UNIT_M), index=1, key=f"mu_ku_{key}")
        kerr = st.number_input("How well you know that distance (±)", 0.0, 1000.0, 0.5, 0.1,
                               key=f"mu_kerr_{key}", help="Tape measure error, in the same unit.")
        if st.button("Apply scale from these two points", type="primary", key=f"mu_scale_{key}"):
            try:
                sigs = (ss.get(f"measure_sig_{key}") or [0, 0])[:2]
                factor, record = SM.apply_two_point_scale(
                    rec, picks[0], picks[1], known, ku, dense=dense, up_axis=_up_axis(scale),
                    pick_sigmas=sigs, known_uncertainty=SM.to_metres(kerr, ku))
                store_scale(record)
                items = ss.get("measurements") or []
                if items:
                    ss["measurements"] = SM.scale_saved_measurements(items, factor)
                folder = ss.get("out_dir")
                if folder:
                    folder = Path(folder)
                    for ply_ in ("dense_points.ply", "brush_points.ply", "sparse_points.ply"):
                        p_ = folder / ply_
                        if p_.exists() and ply_ != "sparse_points.ply":
                            try:
                                SM.scale_xyz_ply(p_, factor)
                            except (OSError, ValueError):
                                pass
                    for ply_ in ("alignner_splats.ply",):
                        p_ = folder / ply_
                        if p_.exists():
                            try:
                                SM.scale_splat_ply(p_, factor)
                            except (OSError, ValueError):
                                pass
                log = ss.setdefault("scene_log", [])
                log.append(record.note)
                if dense is not None:
                    ss["dense_log_len"] = len(log)     # dense was scaled with the model
                ss.pop("pick_index", None)
                ss.pop("pick_index_key", None)
                ss.pop("export_zip", None)
                ss[f"measure_picks_{key}"] = []
                ss[f"measure_sig_{key}"] = []
                st.success(record.note + " Cameras, points and the dense cloud were scaled together.")
                st.rerun()
            except ValueError as e:
                st.error(str(e))

    ready = finish or (need and len(picks) >= need and mode in ("distance", "height", "angle"))
    if ready and mode != "scale" and len(picks) >= SM.NEED[mode]:
        try:
            item = SM.measure_points(mode, picks, scale, ss.get(f"measure_sig_{key}"), _up_axis(scale))
            st.metric(mode.title(), SM.format_item(item, scale, unit))
            if st.button("Save this measurement", key=f"mu_save_{key}"):
                ss.setdefault("measurements", []).append(item.as_dict())
                ss[f"measure_picks_{key}"] = []
                ss[f"measure_sig_{key}"] = []
                folder = ss.get("out_dir")
                if folder and Path(folder).exists():
                    SM.save_measurements(folder, ss["measurements"], scale)
                st.rerun()
        except ValueError as e:
            st.error(str(e))

    items = ss.get("measurements") or []
    if items:
        st.markdown("**Saved measurements**")
        for i, m in enumerate(items):
            cols = st.columns([4, 1])
            cols[0].write(f"{m.get('kind', '')}: {SM.format_item(m, scale, unit)}")
            if cols[1].button("Delete", key=f"mu_del_{key}_{m.get('id', i)}"):
                items.pop(i)
                ss["measurements"] = items
                st.rerun()
        csv_ = SM.measurements_csv(items, scale, unit)
        js_ = SM.measurements_json(items, scale, unit)
        d1, d2 = st.columns(2)
        d1.download_button("⬇️ Measurements (.csv)", csv_, "alignner_measurements.csv", "text/csv",
                           key=f"mu_csv_{key}")
        d2.download_button("⬇️ Measurements (.json)", js_, "alignner_measurements.json", "application/json",
                           key=f"mu_json_{key}")

"""
Real-world scale and measurements for the splat / dense-cloud viewer.

Scale is applied to the model (cameras, sparse points, dense cloud, splat
positions and sizes) so COLMAP, dense PLY and splat PLY stay in one frame.
A sidecar `alignner_scale.json` records the source, the factor and the
uncertainty, because COLMAP itself has no scale field. Changing coordinates
is safe here: Alignner's scene tools already move cameras and points together.

Measurements live in model units and are shown in mm / cm / m, or inches /
feet. Each one carries an uncertainty from local point spread and, when the
scene is scaled, from the scale reference.
"""
from __future__ import annotations

import csv
import io
import json
import math
import time
import uuid
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import numpy as np

from .pick_index import PickHit
from .scene_tools import apply_similarity

# length of one unit, in metres
UNIT_M = {
    "mm": 0.001, "cm": 0.01, "m": 1.0,
    "in": 0.0254, "ft": 0.3048,
}
METRIC_UNITS = ("mm", "cm", "m")
IMPERIAL_UNITS = ("in", "ft")
SCALE_FILE = "alignner_scale.json"
MEASURE_FILE = "alignner_measurements.json"

Array = Union[np.ndarray, Sequence[float]]


def unit_metres(unit: str) -> float:
    u = (unit or "m").strip().lower()
    aliases = {"millimetre": "mm", "millimeter": "mm", "centimetre": "cm", "centimeter": "cm",
               "metre": "m", "meter": "m", "inch": "in", "inches": "in", "foot": "ft", "feet": "ft"}
    u = aliases.get(u, u)
    if u not in UNIT_M:
        raise ValueError(f"Unknown unit {unit!r}. Use mm, cm, m, in or ft.")
    return UNIT_M[u]


def to_metres(value: float, unit: str) -> float:
    return float(value) * unit_metres(unit)


def from_metres(metres: float, unit: str) -> float:
    return float(metres) / unit_metres(unit)


def convert_length(value: float, src: str, dst: str) -> float:
    return from_metres(to_metres(value, src), dst)


def format_length(model_value: float, scale: "ScaleRecord", unit: str, digits: int = 2) -> str:
    """A length in model units, shown in `unit` when the scene is scaled."""
    if not scale.scaled:
        return f"{model_value:.{digits}f} u"
    metres = model_value * scale.metres_per_unit
    shown = from_metres(metres, unit)
    return f"{shown:.{digits}f} {unit}"


def format_area(model_area: float, scale: "ScaleRecord", unit: str, digits: int = 2) -> str:
    if not scale.scaled:
        return f"{model_area:.{digits}f} u²"
    metres2 = model_area * (scale.metres_per_unit ** 2)
    u = unit_metres(unit)
    shown = metres2 / (u * u)
    return f"{shown:.{digits}f} {unit}²"


# ─────────────────────────────────────────── scale record

@dataclass
class ScaleRecord:
    scaled: bool = False
    metres_per_unit: float = 1.0          # multiply a model length by this to get metres
    source: str = "none"                  # none | sheet | gps | camera_distance | two_point
    uncertainty_rel: float = 0.0          # relative 1-sigma of the scale
    uncertainty_m: Optional[float] = None
    up_axis: str = "unknown"              # y | z | unknown
    applied_factor: float = 1.0           # cumulative uniform scale already applied to coordinates
    known_m: Optional[float] = None
    note: str = ""
    updated: float = field(default_factory=time.time)

    def as_dict(self) -> dict:
        d = asdict(self)
        d["updated"] = float(self.updated)
        return d

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "ScaleRecord":
        if not d:
            return cls()
        keep = {k: d[k] for k in cls.__dataclass_fields__ if k in d}
        return cls(**keep)

    def banner(self) -> str:
        if not self.scaled:
            return ("This scene has no real-world scale yet. Lengths are in model units. "
                    "Set scale from two picked points, the scale sheet, GPS, or a known camera distance.")
        src = {"sheet": "the scale sheet", "gps": "photo GPS", "camera_distance": "a known camera distance",
               "two_point": "two picked points"}.get(self.source, self.source)
        err = ""
        if self.uncertainty_rel:
            err = f" Scale uncertainty about {100 * self.uncertainty_rel:.1f} %."
        elif self.uncertainty_m:
            err = f" Scale uncertainty about {1000 * self.uncertainty_m:.1f} mm."
        return f"Real-world scale is set from {src}. The model is in metres.{err}"


def save_scale(folder: Union[str, Path], record: ScaleRecord) -> Path:
    path = Path(folder) / SCALE_FILE
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.as_dict(), indent=2), encoding="utf-8")
    return path


def load_scale(folder: Union[str, Path]) -> ScaleRecord:
    path = Path(folder) / SCALE_FILE
    if not path.exists():
        return ScaleRecord()
    try:
        return ScaleRecord.from_dict(json.loads(path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return ScaleRecord()


def _sheet_rel(error_mm: float) -> float:
    return max(float(error_mm), 0.05) / 300.0          # sheet diagonal is about 300 mm


def scale_from_sheet_result(error_mm: float, up_axis: str = "z") -> ScaleRecord:
    return ScaleRecord(scaled=True, metres_per_unit=1.0, source="sheet",
                       uncertainty_rel=_sheet_rel(error_mm), uncertainty_m=float(error_mm) / 1000.0,
                       up_axis=up_axis, note=f"Scale sheet fit error {error_mm:.1f} mm")


def scale_from_gps(rms_m: float, scene_m: float, up_axis: str = "z") -> ScaleRecord:
    rel = float(rms_m) / max(float(scene_m), 0.5)
    return ScaleRecord(scaled=True, metres_per_unit=1.0, source="gps",
                       uncertainty_rel=rel, uncertainty_m=float(rms_m), up_axis=up_axis,
                       note=f"GPS fit {rms_m:.2f} m RMS")


def scale_from_camera_distance(factor: float, metres: float, up_axis: str = "unknown") -> ScaleRecord:
    return ScaleRecord(scaled=True, metres_per_unit=1.0, source="camera_distance",
                       uncertainty_rel=0.02, uncertainty_m=0.02 * metres, up_axis=up_axis,
                       applied_factor=float(factor), known_m=float(metres),
                       note=f"Cameras set {metres} m apart (applied ×{factor:.4f})")


# ─────────────────────────────────────────── geometry (model units)

def _p(a: Array) -> np.ndarray:
    return np.asarray(a, np.float64).reshape(3)


def distance(a: Array, b: Array) -> float:
    return float(np.linalg.norm(_p(b) - _p(a)))


def polyline_length(points: Sequence[Array]) -> float:
    if len(points) < 2:
        return 0.0
    P = np.asarray(points, np.float64).reshape(-1, 3)
    return float(np.linalg.norm(np.diff(P, axis=0), axis=1).sum())


def up_vector(up_axis: str) -> np.ndarray:
    if up_axis == "y":
        return np.array([0.0, 1.0, 0.0])
    if up_axis == "z":
        return np.array([0.0, 0.0, 1.0])
    return np.array([0.0, 1.0, 0.0])          # Alignner cameras are Y-down, so Y-up is the usual default


def height_diff(a: Array, b: Array, up_axis: str = "y") -> float:
    """Signed height of b above a along the levelled up-axis."""
    return float((_p(b) - _p(a)) @ up_vector(up_axis))


def angle_deg(a: Array, vertex: Array, c: Array) -> float:
    u, v = _p(a) - _p(vertex), _p(c) - _p(vertex)
    nu, nv = np.linalg.norm(u), np.linalg.norm(v)
    if nu < 1e-12 or nv < 1e-12:
        raise ValueError("Angle needs three distinct points.")
    cos = float(np.clip((u @ v) / (nu * nv), -1.0, 1.0))
    return float(math.degrees(math.acos(cos)))


def polygon_area(points: Sequence[Array]) -> float:
    """Area of a (near-planar) 3D polygon, Newell's method."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    if len(P) < 3:
        return 0.0
    n = np.zeros(3)
    for i in range(len(P)):
        n += np.cross(P[i], P[(i + 1) % len(P)])
    return float(0.5 * np.linalg.norm(n))


def bbox_dims(points: Sequence[Array]) -> Tuple[float, float, float]:
    """Axis-aligned width, depth and height of the picked points (model units)."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    if len(P) == 0:
        return 0.0, 0.0, 0.0
    ext = P.max(0) - P.min(0)
    return float(ext[0]), float(ext[1]), float(ext[2])


def oriented_bbox(points: Sequence[Array], up_axis: str = "y") -> Dict[str, float]:
    """Length × width of the smallest rectangle in the horizontal plane, height along up."""
    P = np.asarray(points, np.float64).reshape(-1, 3)
    up = up_vector(up_axis)
    if len(P) < 2:
        return {"length": 0.0, "width": 0.0, "height": 0.0}
    h = P @ up
    height = float(h.max() - h.min())
    # orthonormal basis of the horizontal plane
    helper = np.array([1.0, 0.0, 0.0]) if abs(up[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, helper)
    x /= np.linalg.norm(x) + 1e-12
    y = np.cross(up, x)
    xy = np.column_stack([P @ x, P @ y]).astype(np.float32)
    if len(P) == 2:
        d = float(np.linalg.norm(xy[1] - xy[0]))
        return {"length": d, "width": 0.0, "height": height}
    import cv2
    (_, _), (a, b), _ = cv2.minAreaRect(xy)
    return {"length": float(max(a, b)), "width": float(min(a, b)), "height": height}


# ─────────────────────────────────────────── uncertainty

def combine_uncertainty(pick_sigmas: Sequence[float], length: float, scale: ScaleRecord) -> float:
    """1-sigma of a length: independent pick errors plus relative scale error."""
    geom = float(np.sqrt(np.sum(np.square(pick_sigmas)))) if pick_sigmas else 0.0
    scale_term = abs(length) * float(scale.uncertainty_rel or 0.0) if scale.scaled else 0.0
    return float(np.sqrt(geom ** 2 + scale_term ** 2))


def hit_sigma(hit: Optional[PickHit], fallback: float = 0.0) -> float:
    return hit.uncertainty() if hit is not None else float(fallback)


# ─────────────────────────────────────────── applying scale

def factor_from_known(p1: Array, p2: Array, known: float, unit: str = "m") -> float:
    """Uniform scale that makes ||p2-p1|| equal `known` in `unit` (result in metres per model unit
    if the model is unscaled; after apply, coordinates are metres)."""
    d = distance(p1, p2)
    if d < 1e-12:
        raise ValueError("Pick two different points.")
    metres = to_metres(known, unit)
    if metres <= 0:
        raise ValueError("The known distance must be positive.")
    return metres / d


def apply_uniform_scale(rec, factor: float, dense=None) -> float:
    """Scale cameras and points together. Dense cloud points scale with them; normals stay unit."""
    s = float(factor)
    if s <= 0 or not math.isfinite(s):
        raise ValueError("Scale factor must be a positive number.")
    apply_similarity(rec, s, np.eye(3), np.zeros(3))
    if dense is not None and getattr(dense, "points", None) is not None:
        dense.points = (np.asarray(dense.points, np.float64) * s).astype(np.float32)
    return s


def scale_point_arrays(xyz: np.ndarray, factor: float) -> np.ndarray:
    return (np.asarray(xyz, np.float64) * float(factor)).astype(np.asarray(xyz).dtype)


def scale_splat_ply(path: Union[str, Path], factor: float) -> None:
    """Uniform scale of a trained splat: positions × s, log-scales + log(s)."""
    from .splat_clean import read_splat_ply, write_splat_ply
    s = float(factor)
    data, head = read_splat_ply(str(path))
    data = data.copy()
    for ax in "xyz":
        data[ax] = data[ax] * s
    log_s = math.log(s)
    for ax in ("scale_0", "scale_1", "scale_2"):
        data[ax] = data[ax] + log_s
    write_splat_ply(str(path), data, head)


def scale_xyz_ply(path: Union[str, Path], factor: float) -> None:
    """Scale a dense / Brush-ready / sparse point PLY in place (binary Alignner layout)."""
    from .dense import DenseCloud, write_ply
    from .splat_make import read_point_ply_full
    P, C, N = read_point_ply_full(str(path))
    P = scale_point_arrays(P, factor)
    cloud = DenseCloud(points=P.astype(np.float32), colors=C, support=np.zeros(len(P), np.int32),
                       pairs_used=0, normals=None if N is None else N.astype(np.float32))
    write_ply(str(path), cloud, normals=N is not None)


def scale_saved_measurements(items: List[dict], factor: float) -> List[dict]:
    s = float(factor)
    out = []
    for m in items:
        mm = dict(m)
        pts = np.asarray(mm.get("points") or [], np.float64).reshape(-1, 3) * s
        mm["points"] = pts.tolist()
        kind = mm.get("kind")
        if kind != "angle":
            mul = s * s if kind == "area" else s
            for k in ("value", "uncertainty"):
                if k in mm and mm[k] is not None:
                    mm[k] = float(mm[k]) * mul
            extras = dict(mm.get("extras") or {})
            for k in ("length", "width", "height"):
                if k in extras:
                    extras[k] = float(extras[k]) * s
            if "aabb" in extras:
                extras["aabb"] = [float(v) * s for v in extras["aabb"]]
            mm["extras"] = extras
        out.append(mm)
    return out


def apply_two_point_scale(rec, p1: Array, p2: Array, known: float, unit: str = "m",
                          dense=None, up_axis: str = "unknown",
                          pick_sigmas: Optional[Sequence[float]] = None,
                          known_uncertainty: float = 0.0) -> Tuple[float, ScaleRecord]:
    """Scale the model so the two picks match the known length. Returns (factor, record)."""
    d = distance(p1, p2)
    factor = factor_from_known(p1, p2, known, unit)
    apply_uniform_scale(rec, factor, dense)
    metres = to_metres(known, unit)
    sig = list(pick_sigmas or [])
    geom = float(np.sqrt(np.sum(np.square(sig)))) if sig else 0.0
    # after scaling, pick sigmas (model units) also scale
    geom_m = geom * factor
    rel = math.sqrt((geom_m / max(metres, 1e-12)) ** 2 + (known_uncertainty / max(metres, 1e-12)) ** 2)
    rec_s = ScaleRecord(scaled=True, metres_per_unit=1.0, source="two_point",
                        uncertainty_rel=rel, uncertainty_m=rel * metres, up_axis=up_axis,
                        applied_factor=factor, known_m=metres,
                        note=f"Two points set to {metres} m (applied ×{factor:.6g})")
    return factor, rec_s


# ─────────────────────────────────────────── measurement records

KINDS = ("distance", "polyline", "height", "angle", "area", "bbox")
NEED = {"distance": 2, "polyline": 2, "height": 2, "angle": 3, "area": 3, "bbox": 2}


@dataclass
class MeasureItem:
    id: str
    kind: str
    points: List[List[float]]
    value: float                          # model units (degrees for angle)
    uncertainty: float
    unit_kind: str                        # length | area | angle
    label: str = ""
    extras: Dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict:
        return asdict(self)


def measure_points(kind: str, points: Sequence[Array], scale: ScaleRecord,
                   pick_sigmas: Optional[Sequence[float]] = None,
                   up_axis: Optional[str] = None) -> MeasureItem:
    kind = kind.lower()
    if kind not in KINDS:
        raise ValueError(f"Unknown measurement {kind!r}.")
    P = [np.asarray(p, np.float64).reshape(3).tolist() for p in points]
    if len(P) < NEED[kind]:
        raise ValueError(f"{kind} needs at least {NEED[kind]} points.")
    up = up_axis or scale.up_axis
    sigs = list(pick_sigmas or [0.0] * len(P))
    extras: Dict[str, float] = {}
    unit_kind = "length"
    if kind == "distance":
        value = distance(P[0], P[1])
        unc = combine_uncertainty(sigs[:2], value, scale)
    elif kind == "polyline":
        value = polyline_length(P)
        unc = combine_uncertainty(sigs, value, scale)
    elif kind == "height":
        value = height_diff(P[0], P[1], up if up in ("y", "z") else "y")
        unc = combine_uncertainty(sigs[:2], abs(value), scale)
    elif kind == "angle":
        value = angle_deg(P[0], P[1], P[2])
        # small-angle: sigma_theta ≈ sigma / arm
        arms = [distance(P[1], P[0]), distance(P[1], P[2])]
        dang = 0.0
        for s, arm in zip(sigs[:3], [arms[0], (sigs[1] if len(sigs) > 1 else 0), arms[1]]):
            if arm > 1e-9:
                dang += (s / arm) ** 2
        unc = math.degrees(math.sqrt(dang))
        unit_kind = "angle"
    elif kind == "area":
        value = polygon_area(P)
        # rough: perimeter × mean pick sigma
        peri = polyline_length(P + [P[0]])
        mean_s = float(np.mean(sigs)) if sigs else 0.0
        geom = peri * mean_s
        scale_term = abs(value) * 2 * float(scale.uncertainty_rel or 0.0) if scale.scaled else 0.0
        unc = math.sqrt(geom ** 2 + scale_term ** 2)
        unit_kind = "area"
    else:  # bbox
        dims = oriented_bbox(P, up if up in ("y", "z") else "y")
        extras = dims
        value = dims["length"]
        unc = combine_uncertainty(sigs, value, scale)
        extras["aabb"] = list(bbox_dims(P))
    return MeasureItem(id=uuid.uuid4().hex[:10], kind=kind, points=P, value=float(value),
                       uncertainty=float(unc), unit_kind=unit_kind, extras=extras)


def format_item(item: Union[MeasureItem, dict], scale: ScaleRecord, unit: str) -> str:
    d = item.as_dict() if isinstance(item, MeasureItem) else item
    kind, value, unc = d["kind"], float(d["value"]), float(d.get("uncertainty") or 0)
    if kind == "angle":
        return f"{value:.1f}° ± {unc:.1f}°"
    if kind == "area":
        body = format_area(value, scale, unit)
        extra = format_area(unc, scale, unit) if scale.scaled else f"{unc:.3g} u²"
        return f"{body} ± {extra}"
    if kind == "bbox":
        ex = d.get("extras") or {}
        bits = [format_length(ex.get(k, 0), scale, unit) for k in ("length", "width", "height")]
        return " × ".join(bits) + f" ± {format_length(unc, scale, unit)}"
    sign = ""
    shown = format_length(value, scale, unit)
    if kind == "height":
        shown = format_length(abs(value), scale, unit)
        sign = "↑ " if value >= 0 else "↓ "
    return f"{sign}{shown} ± {format_length(unc, scale, unit)}"


def save_measurements(folder: Union[str, Path], items: Sequence[Union[MeasureItem, dict]],
                      scale: ScaleRecord) -> Path:
    path = Path(folder) / MEASURE_FILE
    payload = {"scale": scale.as_dict(),
               "measurements": [i.as_dict() if isinstance(i, MeasureItem) else i for i in items]}
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return path


def load_measurements(folder: Union[str, Path]) -> Tuple[ScaleRecord, List[dict]]:
    path = Path(folder) / MEASURE_FILE
    if not path.exists():
        return load_scale(folder), []
    data = json.loads(path.read_text(encoding="utf-8"))
    return ScaleRecord.from_dict(data.get("scale")), list(data.get("measurements") or [])


def measurements_csv(items: Sequence[Union[MeasureItem, dict]], scale: ScaleRecord, unit: str) -> str:
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["id", "kind", "value", "uncertainty", "unit", "display", "n_points", "points"])
    for it in items:
        d = it.as_dict() if isinstance(it, MeasureItem) else it
        display_unit = "deg" if d["kind"] == "angle" else (unit if scale.scaled else "model")
        value, unc = float(d["value"]), float(d.get("uncertainty") or 0)
        if d["kind"] != "angle" and scale.scaled:
            if d["kind"] == "area":
                u = unit_metres(unit)
                value = float(d["value"]) * (scale.metres_per_unit ** 2) / (u * u)
                unc = float(d.get("uncertainty") or 0) * (scale.metres_per_unit ** 2) / (u * u)
            else:
                value = from_metres(float(d["value"]) * scale.metres_per_unit, unit)
                unc = from_metres(float(d.get("uncertainty") or 0) * scale.metres_per_unit, unit)
        w.writerow([d.get("id", ""), d["kind"], f"{value:.6g}", f"{unc:.6g}", display_unit,
                    format_item(d, scale, unit), len(d.get("points") or []),
                    json.dumps(d.get("points") or [])])
    return buf.getvalue()


def measurements_json(items: Sequence[Union[MeasureItem, dict]], scale: ScaleRecord, unit: str) -> str:
    rows = []
    for it in items:
        d = it.as_dict() if isinstance(it, MeasureItem) else dict(it)
        d["display"] = format_item(d, scale, unit)
        d["unit"] = "deg" if d["kind"] == "angle" else (unit if scale.scaled else "model")
        rows.append(d)
    return json.dumps({"scale": scale.as_dict(), "unit": unit, "measurements": rows}, indent=2)


def write_export_sidecars(folder: Union[str, Path], scale: ScaleRecord,
                          items: Optional[Sequence] = None) -> None:
    """Drop scale (and measurements, if any) next to a COLMAP export."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    save_scale(folder, scale)
    if items:
        save_measurements(folder, items, scale)

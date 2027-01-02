"""
Alignner — photo & video alignment for photogrammetry and Gaussian splatting.

Workflow (like RealityScan):  Inputs → Align → Inspect → Scene → Export
Real incremental SfM with bundle adjustment on the CPU, no AI. Exports a
COLMAP folder that Brush, gsplat and Nerfstudio train on directly.
"""
import copy
import io
import os
import subprocess
import sys
import time
import json
import shutil
import zipfile
import zlib
from pathlib import Path

import src  # noqa: F401,E402  (sizes maths threads before NumPy loads)
from src import align_job
import cv2
import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.image_selector import IntelligentImageSelector
from src.sfm import IncrementalSfM, camera_center, export_colmap
from src import scene_tools as T
from src.dense import densify, write_ply, brush_cloud, DenseCloud
from src.video import smart_frames
from src import ignore, pc_guard, hw_tier, work_dir
from src.sections import fmt_time
from src.safe_names import short_stem
from src.thumb_grid import thumb_b64, thumbs_for
from src.splat_clean import read_splat_ply, write_splat_ply, clean_splats
from typing import Optional

st.set_page_config(page_title="Alignner", page_icon="📷", layout="wide", initial_sidebar_state="expanded")

ACCENT = "#c8ff00"
st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.2rem; max-width: 1500px; }}
  h1, h2, h3 {{ letter-spacing: -0.01em; }}
  div[data-testid="stMetric"] {{ background: #15181d; border: 1px solid #23272e; border-radius: 10px; padding: 10px 14px; }}
  div[data-testid="stMetricValue"] {{ font-size: 1.35rem; }}
  .an-title {{ display:flex; align-items:baseline; gap:12px; margin-bottom:.2rem }}
  .an-title b {{ font-size:1.6rem; }}
  .an-title span {{ color:#8a919b; font-size:.95rem }}
  .an-step {{ color:#8a919b; font-size:.85rem; margin:-.4rem 0 .8rem }}
  .thumb {{ position:relative; border-radius:8px; overflow:hidden; border:2px solid #23272e; margin-bottom:6px }}
  .thumb.ok {{ border-color:#3a5a00 }}
  .thumb.bad {{ border-color:#6b1d1d }}
  .thumb img {{ width:100%; display:block }}
  .thumb .badge {{ position:absolute; right:4px; bottom:4px; font:600 11px/1 system-ui; padding:3px 6px; border-radius:6px; background:rgba(0,0,0,.7); color:{ACCENT} }}
  .thumb.bad .badge {{ color:#ff8a8a }}
  .thumb .name {{ position:absolute; left:4px; top:4px; font:500 10px/1 system-ui; padding:2px 5px; border-radius:5px; background:rgba(0,0,0,.55); color:#ddd; max-width:90%; overflow:hidden; text-overflow:ellipsis; white-space:nowrap }}
</style>
<div class="an-title"><b>📷 Alignner</b><span>photogrammetry &amp; Gaussian splatting · CPU-first · optional CUDA refinement</span></div>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────── sidebar: quality presets
PRESETS = {
    # measured on a real 52-photo phone set: 8k → 16k features placed 52/52 instead of 51/52,
    # 17k → 27k points (1,479 per photo), slightly lower reprojection error
    "Preview (fast)": dict(detector="sift", max_features=6000, ratio=0.8, min_inliers=25),
    "Normal": dict(detector="sift", max_features=16000, ratio=0.8, min_inliers=30),
    "High detail": dict(detector="sift", max_features=24000, ratio=0.78, min_inliers=40),
}
with st.sidebar:
    st.header("Alignment")
    preset = st.radio("Quality", list(PRESETS), index=1,
                      help="Preview is quick for checking a capture; High detail finds more points for big or detailed scenes.")
    p = dict(PRESETS[preset])
    with st.expander("Advanced"):
        p["max_features"] = st.slider("Features per image", 2000, 30000, p["max_features"], 1000)
        p["ratio"] = st.slider("Match strictness (lower = stricter)", 0.6, 0.9, p["ratio"], 0.02)
        p["min_inliers"] = st.slider("Min verified matches per pair", 15, 100, p["min_inliers"])
        focal = st.number_input("Focal length (px) — 0 = from photo EXIF, then refined", 0.0, step=50.0)
        exhaustive_limit = st.slider("Match every pair up to N images", 20, 150, 60,
                                     help="Above this, neighbours + visual retrieval are matched (much faster).")
        window = st.slider("Sequential neighbours", 4, 30, 12)
        p["detector"] = st.selectbox("Features", ["sift", "orb"], index=0)
        wide = st.radio("Wide-angle matching", ["Auto", "On", "Off"], horizontal=True,
                        help="For photos taken far apart (few photos round an object). Auto: on for 10 photos or "
                             "fewer, and as a retry when photos weren't placed. Slower matching.")
        mixed = st.radio("Mixed sources (different cameras / videos / web photos)", ["Auto", "On", "Off"],
                         horizontal=True,
                         help="Photos of one object from different phones, videos or websites, each with its own "
                              "lens and zoom. Every photo then gets its own focal length in the final refinement. "
                              "Auto: on when the photos have no lens data and come in 3+ sizes.")
        diag = st.toggle("Save matching diagnostics", False,
                         help="Records how feature tracks were joined, rejected and kept (for investigating "
                              "matching). Results are unchanged; files can be large.")
    st.header("Video")
    max_frames = st.slider("Frames to keep per video", 12, 300, 80,
                           help="Picked by how far the view moved, sharpest first — pauses and blurry frames are skipped. "
                                "For a full circle round an object, 36–80 is plenty; 12 is the minimum.")
    video_mode = st.radio("Kind of video", ["Auto-detect", "Camera moves round it", "Object spins (turntable)",
                                            "Edited video (reviews, ads)"],
                          help="Turntable: camera on a tripod, object rotating. The still background is removed "
                               "so only the object is aligned and splatted. Edited video: cuts between shots "
                               "(car reviews, product videos, YouTube): each shot is handled on its own and gets "
                               "its own lens, still shots are skipped, and burned-in logos/captions are hidden. "
                               "Auto-detect switches to it when it finds cuts.")
    keep_subject = st.toggle("Edited video: keep only the main subject", True,
                             help="For reviews and product videos: keeps the frames that match across many shots "
                                  "(the car / product) with many more of its angles, and drops the road, interior, "
                                  "screens and other cars. Slower (the video is read three times).")
    st.header("Preflight")
    use_selection = st.checkbox("Remove strong near-duplicates", value=False)
    review_threshold = st.slider("Flag blur below", 5.0, 80.0, 18.0, 1.0)
    from src.versions import library_versions
    st.caption(library_versions())

ss = st.session_state
def _is_local() -> bool:
    """True when Alignner runs on this computer (desktop app / localhost), so
    results can be written straight to the user's folders."""
    if os.environ.get("ALIGNNER_DESKTOP"):
        return True
    try:
        host = (st.context.headers.get("Host") or "").split(":")[0].lower()
        return host in ("localhost", "127.0.0.1", "[::1]", "::1")
    except Exception:  # noqa: BLE001
        return False


DESKTOP = _is_local()


def save_folder(name: str) -> Path:
    """Documents/Alignner/<name>_<time> (desktop app: results go straight to disk)."""
    docs = Path.home() / "Documents"
    base = (docs if docs.exists() else Path.home()) / "Alignner"
    out = base / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    return out


def open_folder(p: Path) -> None:
    try:
        if os.name == "nt":
            os.startfile(str(p))                      # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(p)])
        else:
            subprocess.Popen(["xdg-open", str(p)])
    except Exception:  # noqa: BLE001
        pass

# Newer Streamlit replaced use_container_width with width="stretch".
_ver = tuple(int(x) for x in st.__version__.split(".")[:2] if x.isdigit())
FULL = {"width": "stretch"} if _ver >= (1, 50) else {"use_container_width": True}


# ─────────────────────────────────────────── helpers
def extract_frames(video_bytes, filename, target, mode, tmpdir: Path, progress=None, subject=True, sections=None,
                   removals=None):
    stem_ = short_stem(filename)                    # long web-download names pass Windows' path limit
    vp = tmpdir.parent / (stem_ + Path(filename).suffix)
    vp.write_bytes(video_bytes)
    try:
        if sections:
            # you marked where the subject is: frames from those parts only (no guessing)
            return smart_frames(str(vp), str(tmpdir), target=target, mode=mode, sections=sections, removals=removals,
                                progress=progress)
        if mode in ("auto", "footage") and subject:
            look = tmpdir.parent / f"_look_{stem_}"
            vf = smart_frames(str(vp), str(look), target=target, mode=mode, removals=removals,
                              progress=(lambda f, m: progress(0.25 * f, m)) if progress else None)
            if vf.info.get("mode") == "footage":
                # edited video: keep only the main subject (what matches across shots), with many frames
                from src.subject import subject_frames
                r = subject_frames(str(vp), str(tmpdir.parent / f"_subject_{stem_}"), first_look=vf,
                                   removals=removals, progress=(lambda f, m: progress(0.25 + 0.75 * f, m)) if progress else None)
                if r.get("subject_shots"):
                    for p_ in r["paths"]:
                        ignore.move_with_mask(p_, str(tmpdir / Path(p_).name))
                    vf.paths = [str(tmpdir / Path(p_).name) for p_ in r["paths"]]
                    vf.info.update(subject_shots=len(r["subject_shots"]), dropped=r.get("dropped", 0))
                    return vf
            # not edited footage (or no clear subject): keep the first pass's frames
            for p_ in vf.paths:
                ignore.move_with_mask(p_, str(tmpdir / Path(p_).name))
            vf.paths = [str(tmpdir / Path(p_).name) for p_ in vf.paths]
            return vf
        vf = smart_frames(str(vp), str(tmpdir), target=target, mode=mode, removals=removals, progress=progress)
    finally:
        vp.unlink(missing_ok=True)
    return vf


def _video_key(vf) -> str:
    return f"{vf.name}:{vf.size}"


_section_marker = None


def section_marker(**kw):
    """Buttons under a playing video to mark sections while it plays (components/section_marker)."""
    global _section_marker
    if _section_marker is None:
        import streamlit.components.v1 as components
        _section_marker = components.declare_component(
            "section_marker", path=str(Path(__file__).parent / "components" / "section_marker"))
    return _section_marker(**kw)


_mask_brush = None


def mask_brush(**kw):
    """Paint what stays (green) and what goes (red) on a photo's cut-out (components/mask_brush)."""
    global _mask_brush
    if _mask_brush is None:
        import streamlit.components.v1 as components
        _mask_brush = components.declare_component(
            "mask_brush", path=str(Path(__file__).parent / "components" / "mask_brush"))
    return _mask_brush(**kw)


def _data_url(img: np.ndarray, ext: str = ".jpg") -> str:
    import base64
    ok, buf = cv2.imencode(ext, img, [cv2.IMWRITE_JPEG_QUALITY, 88] if ext == ".jpg" else [])
    kind = "jpeg" if ext == ".jpg" else "png"
    return f"data:image/{kind};base64," + base64.b64encode(buf.tobytes()).decode() if ok else ""


def photo_strokes(path: str) -> list:
    """The brush strokes painted on a photo so far, in the photo's own pixels."""
    return (ss.get("photo_strokes") or {}).get(path) or []


def brush_exact() -> bool:
    """Only your paint decides what stays (no trimming near your strokes); on unless you turn it off."""
    return bool(ss.get("brush_exact", True))


def auto_mask(path: str) -> Optional[np.ndarray]:
    """The automatic cut-out of a photo (1 = subject), if it has one."""
    f = (ss.get("photo_auto") or {}).get(path)
    if not f or not Path(f).exists():
        return None
    m = cv2.imread(f, cv2.IMREAD_GRAYSCALE)
    return None if m is None else (m > 127).astype(np.uint8)


def finished_cutouts(paths) -> dict:
    """The cut-outs you finished (automatic, or touched up with the brush) as masks, for lining
    up: those photos are used exactly as you see them."""
    from src import photo_boxes as pb
    drawn = ss.get("photo_boxes") or {}
    out = {}
    for p in paths:
        base = auto_mask(p)
        if base is None and not photo_strokes(p):
            continue
        rgba = pb.cutout(p, drawn.get(p), side=1600, strokes=photo_strokes(p) or None, base=base,
                         exact=brush_exact())
        if rgba is not None and (rgba[..., 3] > 127).any():
            out[p] = (rgba[..., 3] > 127).astype(np.uint8)
    return out


def auto_cut_panel(paths) -> None:
    """Cut the subject out of every photo by itself: camera stayed put, or walked round it."""
    from src import auto_cut
    auto = ss.setdefault("photo_auto", {})
    drawn = ss.setdefault("photo_boxes", {})
    with st.expander("✨ Select the object on every photo automatically" + (f" ({len(auto)} done)" if auto else ""),
                     expanded=False):
        st.caption("No drawing needed. Alignner finds the subject on its own, then you check each photo below "
                   "and fix what it got wrong with the brush.")
        still = st.radio(
            "How was it shot?", ["The camera stayed put and the subject moved", "I walked round the subject"],
            key="autocut_how",
            help="Camera stayed put: a car driving past, a turntable, someone walking through. What every "
                 "photo shares is the background; what changes is the subject, and its shadow is left out.\n\n"
                 "Walked round: a 360 of a car. The photos are lined up first; the subject is what every "
                 "camera points at, without the floor under it.").startswith("The camera")
        bg_file = None
        if still:
            bg_file = st.file_uploader(
                "A photo of the empty scene (optional)", type=["jpg", "jpeg", "png", "webp"], key="autocut_bg",
                help="Needed for a turntable or anything that never moves out of the middle of the picture. "
                     "Without it, the subject has to move across the picture between photos.")
        a1_, a2_ = st.columns(2)
        if a1_.button(f"✨ Select on {len(paths)} photo{'s' if len(paths) != 1 else ''}", type="primary",
                      key="autocut_go", disabled=len(paths) < (1 if bg_file else 3), **FULL):
            out_dir = Path(ss["workdir"]) / "auto_cut"
            shutil.rmtree(out_dir, ignore_errors=True); out_dir.mkdir(parents=True)
            bar = st.progress(0.0)
            bgp = None
            if bg_file is not None:
                bgp = str(out_dir / ("empty_scene" + Path(bg_file.name).suffix.lower()))
                Path(bgp).write_bytes(bg_file.getvalue())
            prog = lambda f, m: bar.progress(min(1.0, max(0.0, float(f))), m)
            try:
                masks = (auto_cut.still_camera(paths, prog, background=bgp) if still
                         else auto_cut.walk_around(paths, prog))
            except (ValueError, RuntimeError) as e:
                masks = {}
                st.error(str(e))
            for p_ in [p_ for p_, v_ in drawn.items() if v_ is None and p_ in auto]:
                drawn.pop(p_)                    # last run's: replaced below
            auto.clear()
            for p_, m_ in masks.items():
                if m_ is None or not m_.any():
                    continue
                f_ = out_dir / f"{zlib.crc32(p_.encode()):08x}.png"
                cv2.imwrite(str(f_), m_.astype(np.uint8) * 255)
                auto[p_] = str(f_)
                drawn.setdefault(p_, None)       # counts as cut out
            ss.pop("pbox_cuts", None)
            if masks:
                miss = len(paths) - len(auto)
                ss["autocut_note"] = (f"Selected the object on {len(auto)} of {len(paths)} photos"
                                      + (f"; {miss} found nothing (draw round those or paint them)" if miss else "")
                                      + ". Check each one below and fix it with the brush if needed.")
                st.rerun()
        if a2_.button("Remove the automatic selections", disabled=not auto, key="autocut_clear", **FULL):
            for p_ in [p_ for p_, v_ in drawn.items() if v_ is None and p_ in auto and not photo_strokes(p_)]:
                drawn.pop(p_)
            auto.clear(); ss.pop("pbox_cuts", None); ss.pop("autocut_note", None)
            st.rerun()
        if ss.get("autocut_note") and auto:
            st.caption(ss["autocut_note"])


_splat_studio = None


def splat_studio(**kw):
    """The Scene and Stats panes of the Brush studio: the splat drawn live while Brush trains (components/splat_studio)."""
    global _splat_studio
    if _splat_studio is None:
        import streamlit.components.v1 as components
        _splat_studio = components.declare_component(
            "splat_studio", path=str(Path(__file__).parent / "components" / "splat_studio"))
    return _splat_studio(**kw)


def _studio_cameras(out_dir: Optional[Path]) -> list:
    """The export's cameras for the studio view, read once per prepared export."""
    if out_dir is None or not (out_dir / "sparse" / "0").is_dir():
        return []
    key = (str(out_dir), (out_dir / "sparse" / "0").stat().st_mtime)
    if ss.get("studio_cams_key") != key:
        from src.splat_make import load_colmap
        from src.splat_live import cameras
        try:
            ss["studio_cams"] = cameras(load_colmap(str(out_dir)))
        except Exception:  # noqa: BLE001 — the view then starts from a plain spot
            ss["studio_cams"] = []
        ss["studio_cams_key"] = key
    return ss["studio_cams"]


def _live_id() -> str:
    if "live_id" not in ss:
        import uuid
        from src.splat_live import clean_old
        clean_old()
        ss["live_id"] = uuid.uuid4().hex[:16]
    return ss["live_id"]


def _video_on_disk(vf) -> Path:
    """The uploaded video written to disk once, to look at its frames while marking sections."""
    cache = ss.setdefault("video_cache", {})
    key = _video_key(vf)
    p_ = cache.get(key)
    if not p_ or not Path(p_).exists():
        d = Path(work_dir.make(prefix="alignner_vid_"))
        p_ = str(d / (short_stem(vf.name) + Path(vf.name).suffix))
        Path(p_).write_bytes(vf.getvalue())
        cache[key] = p_
    return Path(p_)


@st.cache_data(show_spinner=False, max_entries=32)
def _timeline_png(video_path: str, sections_json: str) -> bytes:
    from src.sections import Section, timeline_strip
    secs = [Section.from_dict(d) for d in json.loads(sections_json)]
    img = timeline_strip(video_path, secs, n=14, thumb_h=64)
    if img is None:
        return b""
    ok, buf = cv2.imencode(".png", img)
    return buf.tobytes() if ok else b""


def video_sections(vf) -> list:
    """The subject sections marked for this video (Section objects, cleaned)."""
    from src.sections import Section, clean_sections
    return clean_sections([Section.from_dict(d) for d in ss.get("sections", {}).get(_video_key(vf), [])])


def video_removals(vf) -> list:
    """What you marked to leave out of this video (ignore.Removal objects)."""
    return [ignore.Removal.from_dict(d) for d in ss.get("removals", {}).get(_video_key(vf), [])]


def removal_picker(vf, box, t: float, poly=None) -> None:
    """Mark what to keep or leave out, with a box or a lasso: keep only the car, or leave out a
    presenter walking round it, a passer-by, a logo."""
    from src.sections import fmt_time
    key = _video_key(vf)
    store = ss.setdefault("removals", {})
    rems = video_removals(vf)
    st.markdown("**Keep or leave something out** · keep only the car, or leave out a presenter walking "
                "round it, a passer-by, a logo")
    st.caption("Draw round it on the frame above (box or lasso), then press a button. *Follow it* tracks it "
               "through that shot, moving and resizing your outline with it, until the shot cuts or it leaves "
               "the frame: mark it once in each shot. If it turns a lot within a shot, draw it again on a later "
               "frame. *Keep only this* ignores everything outside the outline in those frames; *leave it out* "
               "ignores the inside. *Same spot all video* is for a logo or watermark that never moves. Ignored "
               "areas are skipped when lining up, in the dense cloud and the splats, and the export tells Brush "
               "to skip them too.")

    def add(**kw):
        if poly:
            r_ = ignore.Removal.from_lasso([x for x, _ in poly], [y for _, y in poly], float(t), **kw)
        else:
            r_ = ignore.Removal(box, float(t), **kw)
        if r_ is not None:
            rems.append(r_)
            store[key] = [x.to_dict() for x in rems]
        st.rerun()

    c0_, c1_, c2_ = st.columns(3)
    if c0_.button("✅ Follow it and keep only this", disabled=box is None, key=f"rm_keep_{key}"):
        add(keep=True)
    if c1_.button("🚫 Follow it and leave it out", disabled=box is None, key=f"rm_add_{key}"):
        add()
    if c2_.button("🚫 Same spot all video (logo)", disabled=box is None, key=f"rm_all_{key}"):
        add(everywhere=True)
    for i_, r_ in enumerate(rems):
        r1_, r2_ = st.columns([6, 1])
        what = "keep only this" if r_.keep else "leave out"
        how = "lasso" if r_.poly else "box"
        r1_.markdown(("✅" if r_.keep else "🚫") + f" **{i_ + 1}.** {what} ({how}), "
                     + ("the same spot on every frame" if r_.everywhere else f"followed from {fmt_time(r_.at)}"))
        if r2_.button("✕", key=f"rm_rm_{key}_{i_}", help="Stop using this"):
            rems.pop(i_)
            store[key] = [x.to_dict() for x in rems]
            st.rerun()


def section_picker(vf) -> None:
    """Mark as many stretches of one video as you like where the subject really shows,
    each with an optional box round it."""
    from src.sections import (Section, clean_sections, covered, fmt_time, frame_at, parse_sections,
                              sections_text, video_info)
    key = _video_key(vf)
    store = ss.setdefault("sections", {})
    secs = [Section.from_dict(d) for d in store.get(key, [])]
    vp = _video_on_disk(vf)
    try:
        info = video_info(str(vp))
    except ValueError:
        st.warning(f"{vf.name}: couldn't open this video to mark sections.")
        return
    dur = float(info["duration"])
    head = (f"🎬 {vf.name} · {len(secs)} subject section{'s' if len(secs) != 1 else ''} "
            f"({fmt_time(covered(secs))} of {fmt_time(dur)})" if secs
            else f"🎬 {vf.name} · whole video ({fmt_time(dur)}) · mark the parts that show the subject")
    n_rm = len(video_removals(vf))
    if n_rm:
        rr_ = video_removals(vf)
        n_k = sum(r_.keep for r_ in rr_)
        if n_k:
            head += f" · {n_k} kept-only outline{'s' if n_k != 1 else ''}"
        if n_rm - n_k:
            head += f" · {n_rm - n_k} thing{'s' if n_rm - n_k != 1 else ''} left out"
    with st.expander(head, expanded=False):
        if dur <= 0:
            st.warning("Couldn't read how long this video is.")
            return
        st.caption("Play the video and mark the parts where the subject really shows: press **Start here** and "
                   "**End here**, or press **Mark while playing** (or hold-tap **M**) at the start and again at the "
                   "end. Add as many as you like: frames are only taken from inside them (the presenter, road, "
                   "dashboard and other cars stay out). Leave it empty to use the whole video.")
        st.video(str(vp))
        ev_ = section_marker(sections=[{"start": s_.start, "end": s_.end} for s_ in secs], duration=dur,
                             key=f"marker_{key}", default=None)
        seen_ = ss.setdefault("marker_seen", set())
        if isinstance(ev_, dict) and ev_.get("id") and ev_["id"] not in seen_:
            seen_.add(ev_["id"])
            try:
                if ev_.get("action") == "add":
                    a_, b_ = sorted((float(ev_["start"]), float(ev_["end"])))
                    if b_ - a_ >= 0.2:
                        secs.append(Section(a_, b_))
                        secs = clean_sections(secs, dur)
                        store[key] = [s_.to_dict() for s_ in secs]
                elif ev_.get("action") == "frame":            # look at this frame below (to draw a box)
                    ss[f"sec_t_{key}"] = round(min(dur, max(0.0, float(ev_["t"]))), 1)
            except (KeyError, TypeError, ValueError):
                pass
        st.caption("If the video doesn't play here (some phone videos don't play in a browser), use the "
                   "slider below instead. Optional: drag a box round the subject on the frame before adding a "
                   "section; *Line up the object only* then cuts it out starting from your box.")
        if secs:
            png = _timeline_png(str(vp), json.dumps([s_.to_dict() for s_ in secs]))
            if png:
                st.image(png, caption="Green = your sections (the rest is left out) · orange dot = box", **FULL)
        t_key = f"sec_t_{key}"
        if t_key in ss:
            t = st.slider("Look at (seconds)", 0.0, dur, step=0.1, format="%.1f", key=t_key)
        else:
            t = st.slider("Look at (seconds)", 0.0, dur, 0.0, step=0.1, format="%.1f", key=t_key)
        img = frame_at(str(vp), t, side=900)
        box, poly = None, None
        if img is not None:
            h_, w_ = img.shape[:2]
            fig = go.Figure(go.Image(z=img[:, :, ::-1]))
            for s_ in secs:                               # show boxes of sections drawn near this frame
                if s_.box and s_.box_at is not None and abs(s_.box_at - t) < 0.06:
                    x0, y0, x1, y1 = s_.box
                    fig.add_shape(type="rect", x0=x0 * w_, y0=y0 * h_, x1=x1 * w_, y1=y1 * h_,
                                  line=dict(color="#ffa500", width=3))
            for r_ in video_removals(vf):                 # what you keep (green) or leave out (red) on this frame
                if r_.everywhere or abs(r_.at - t) < 0.06:
                    pts_ = r_.outline()
                    path_ = "M " + " L ".join(f"{x * w_:.1f},{y * h_:.1f}" for x, y in pts_) + " Z"
                    fig.add_shape(type="path", path=path_,
                                  line=dict(color="#30a46c" if r_.keep else "#e5484d", width=3,
                                            dash="dash" if r_.everywhere else "solid"))
            lasso_on = st.radio("Draw with", ["Box", "Lasso"], horizontal=True, key=f"sec_draw_{key}",
                                help="Lasso: draw freehand round the subject or the person, closer to "
                                     "their outline than a box") == "Lasso"
            fig.update_layout(dragmode="lasso" if lasso_on else "select", margin=dict(l=0, r=0, t=0, b=0),
                              height=int(h_ * 0.62), xaxis=dict(visible=False), yaxis=dict(visible=False))
            ev = st.plotly_chart(fig, key=f"sec_box_{key}_{t:.1f}_{int(lasso_on)}", on_select="rerun",
                                 selection_mode=("box", "lasso"), **FULL)
            try:
                sel_ = ev.selection if ev else None
                la = sel_.lasso[-1] if sel_ and sel_.lasso else None
                bx = sel_.box[-1] if sel_ and sel_.box else None
                if la and len(la.get("x", [])) >= 3:
                    pl = ignore.clean_poly([(x / w_, y / h_) for x, y in zip(la["x"], la["y"])])
                    if pl:
                        poly = pl
                        a_ = np.array(pl)
                        box = (float(a_[:, 0].min()), float(a_[:, 1].min()),
                               float(a_[:, 0].max()), float(a_[:, 1].max()))
                elif bx:
                    xs, ys = sorted(bx["x"]), sorted(bx["y"])
                    box = (xs[0] / w_, ys[0] / h_, xs[1] / w_, ys[1] / h_)
            except (AttributeError, KeyError, IndexError, TypeError):
                box, poly = None, None
        a_key, b_key = f"sec_a_{key}", f"sec_b_{key}"
        c1_, c2_, c3_ = st.columns(3)
        if c1_.button("⏮ Start here", key=f"sec_start_{key}"):
            ss[a_key] = t
        if c2_.button("⏭ End here", key=f"sec_end_{key}"):
            ss[b_key] = t
        a_, b_ = ss.get(a_key), ss.get(b_key)
        ready = a_ is not None and b_ is not None and abs(b_ - a_) >= 0.2
        lo, hi = (min(a_, b_), max(a_, b_)) if ready else (None, None)
        box_ok = box is not None and ready and lo <= t <= hi
        if c3_.button("➕ Add section", type="primary", disabled=not ready, key=f"sec_add_{key}"):
            secs.append(Section(lo, hi, box if box_ok else None, t if box_ok else None))
            store[key] = [s_.to_dict() for s_ in clean_sections(secs, dur)]
            ss.pop(a_key, None); ss.pop(b_key, None)
            st.rerun()
        new_txt = (f"New section: {fmt_time(a_) if a_ is not None else '…'} → "
                   f"{fmt_time(b_) if b_ is not None else '…'}")
        if box is not None:
            new_txt += (" · with your box round the subject" if box_ok
                        else " · the box is only kept when this frame is inside the section")
        st.caption(new_txt)
        for i_, s_ in enumerate(secs):
            r1_, r2_ = st.columns([6, 1])
            r1_.markdown(f"**{i_ + 1}.** {fmt_time(s_.start)} → {fmt_time(s_.end)} "
                         f"({s_.end - s_.start:.1f} s)" + (f" · box at {fmt_time(s_.box_at)}" if s_.box else ""))
            if r2_.button("✕", key=f"sec_rm_{key}_{i_}", help="Remove this section"):
                secs.pop(i_)
                store[key] = [x.to_dict() for x in secs]
                st.rerun()
        typed = st.text_input("Or type them (start-end, comma between sections)", value=sections_text(secs),
                              placeholder="0:12-0:30, 1:05-1:20, 3:40-4:02", key=f"sec_txt_{key}_{zlib.crc32(sections_text(secs).encode())}")
        if st.button("Use these times", key=f"sec_use_{key}", disabled=typed.strip() == sections_text(secs)):
            try:
                new = parse_sections(typed)
            except ValueError as e:
                st.error(str(e))
            else:
                for n_ in new:                            # keep a box whose frame is still inside
                    for o_ in secs:
                        if o_.box and o_.box_at is not None and n_.start <= o_.box_at <= n_.end and not n_.box:
                            n_.box, n_.box_at = o_.box, o_.box_at
                store[key] = [s_.to_dict() for s_ in clean_sections(new, dur)]
                st.rerun()
        removal_picker(vf, box, t, poly)
        if secs:
            clip_key, sig_ = f"sec_clips_{key}", sections_text(secs)
            made = ss.get(clip_key)
            if made and made[0] != sig_:
                made = None; ss.pop(clip_key, None)
            if made is None:
                if st.button(f"🎞️ Make {len(secs)} clip{'s' if len(secs) != 1 else ''} of these sections",
                             key=f"sec_mkclips_{key}"):
                    from src.sections import clips_zip, cut_clips
                    folder_ = f"{short_stem(vf.name)}_sections"
                    out_ = Path(work_dir.make(prefix="alignner_clips_")) / folder_
                    with st.spinner("Cutting the sections out of the video…"):
                        try:
                            clips_ = cut_clips(str(vp), secs, str(out_))
                        except (ValueError, OSError) as e:
                            st.error(f"Couldn't cut the clips: {e}")
                        else:
                            ss[clip_key] = (sig_, clips_zip(clips_, folder_), str(out_), clips_)
                            st.rerun()
            else:
                clips_ = [c_ for c_ in (made[3] if len(made) > 3 else sorted(map(str, Path(made[2]).glob("*.mp4"))))
                          if Path(c_).is_file()]
                if not clips_:                        # the temporary clips are gone: cut them again
                    ss.pop(clip_key, None)
                    st.rerun()
                d1_, d2_ = st.columns(2)
                if len(clips_) == 1:
                    # one clip: hand back the video itself, ready to play (no zip to open first)
                    d1_.download_button("⬇️ Download the section clip (.mp4)", Path(clips_[0]).read_bytes(),
                                        Path(clips_[0]).name, "video/mp4", key=f"sec_dlclip1_{key}", **FULL)
                else:
                    d1_.download_button(f"⬇️ Download the {len(clips_)} section clips (.zip)", made[1],
                                        f"{short_stem(vf.name)}_sections.zip", "application/zip",
                                        key=f"sec_dlclips_{key}", **FULL)
                if DESKTOP and d2_.button("📂 Save the clips in a folder", key=f"sec_saveclips_{key}", **FULL):
                    dst_ = save_folder(f"{short_stem(vf.name)}_sections")
                    for f_ in Path(made[2]).glob("*"):
                        shutil.copy2(f_, dst_ / f_.name)
                    open_folder(dst_)
                    st.caption(f"Saved in {dst_}")
                if st.toggle(f"▶️ Watch the clip{'s' if len(clips_) != 1 else ''} here", value=len(clips_) == 1,
                             key=f"sec_watch_{key}"):           # (already inside an expander: no expander here)
                    for c_ in clips_:
                        st.caption(Path(c_).name)
                        st.video(c_)


# ─────────────────────────────────────────── 🎛️ Video tools: FFmpeg with buttons, and video → splat
VT_CSS = f"""<style>
  .vt-chips {{ display:flex; flex-wrap:wrap; gap:6px; margin:.1rem 0 .6rem }}
  .vt-chips span {{ font:500 12px/1 system-ui; padding:6px 9px; border-radius:999px; background:#15181d;
                   border:1px solid #23272e; color:#c9ced6 }}
  .vt-chips span b {{ color:#fff }}
  .vt-chips span.ok {{ border-color:#3a5a00; color:{ACCENT} }}
  .vt-chips span.warn {{ border-color:#6b4a00; color:#ffc46b }}
  .vt-big {{ display:flex; gap:10px; flex-wrap:wrap; margin:.3rem 0 .5rem }}
  .vt-big div {{ background:#15181d; border:1px solid #23272e; border-radius:10px; padding:8px 12px; min-width:110px }}
  .vt-big div small {{ display:block; color:#8a919b; font-size:11px }}
  .vt-big div b {{ font-size:1.15rem; color:#fff }}
  .vt-stages {{ display:flex; gap:6px; flex-wrap:wrap; margin:.4rem 0 }}
  .vt-stages span {{ font:600 12px/1 system-ui; padding:7px 11px; border-radius:8px; background:#15181d;
                    border:1px solid #23272e; color:#6b727c }}
  .vt-stages span.done {{ color:{ACCENT}; border-color:#3a5a00 }}
  .vt-stages span.running {{ color:#0b0d10; background:{ACCENT}; border-color:{ACCENT}; animation:vtpulse 1.4s infinite }}
  .vt-stages span.failed {{ color:#ff8a8a; border-color:#6b1d1d }}
  .vt-stages span.stopped {{ color:#ffc46b; border-color:#6b4a00 }}
  .vt-stages span.skipped {{ opacity:.45; text-decoration:line-through }}
  @keyframes vtpulse {{ 0%,100% {{ opacity:1 }} 50% {{ opacity:.65 }} }}
</style>"""

VT_SIZES = [0, 3840, 2560, 1920, 1600, 1280, 960, 640, 480]
VT_TURNS = [0, 90, 180, 270]


def _vt_size_label(v: int) -> str:
    return "As filmed" if not v else f"{v}px"


def _vt_turn_label(v: int) -> str:
    return {0: "Upright", 90: "↻ 90°", 180: "↻ 180°", 270: "↺ 90°"}[v]


def _choice(label, options, key, default=None, fmt=None, help=None, disabled=False):
    """One-tap choice: a row of buttons where Streamlit has them, round buttons otherwise.
    Always gives one of the options (tapping the chosen one again keeps it)."""
    fmt = fmt or str
    default = default if default in options else options[0]
    if hasattr(st, "segmented_control"):
        last = ss.get(f"{key}__last", default)
        v = st.segmented_control(label, options, default=default, key=key, format_func=fmt, help=help,
                                 disabled=disabled)
        if v is None:
            v = last if last in options else default
        ss[f"{key}__last"] = v
        return v
    return st.radio(label, options, index=options.index(default), key=key, format_func=fmt, horizontal=True,
                    help=help, disabled=disabled)


def _pop(label: str):
    """A small pop-out (or a bordered box on an older Streamlit) — expanders can't sit inside expanders."""
    if hasattr(st, "popover"):
        return st.popover(label)
    box = st.container(border=True)
    box.markdown(f"**{label}**")
    return box


def _ff() -> str:
    """The FFmpeg this computer has ("" = none: the built-in reader is used instead)."""
    from src import ffmpeg_tools as F
    if "ff_exe" not in ss:
        ss["ff_exe"] = F.find_ffmpeg() or ""
    return ss["ff_exe"]


@st.cache_data(show_spinner=False, max_entries=32)
def _vt_probe(path: str, ff: str):
    from src import ffmpeg_tools as F
    return F.probe(path, ff)


@st.cache_data(show_spinner=False, max_entries=32)
def _vt_cuts(path: str, a: float, b: float, sens: float, ff: str) -> list:
    from src import ffmpeg_tools as F
    return [float(x) for x in F.find_cuts(path, start=a, end=b, sensitivity=sens, ff=ff)]


@st.cache_data(show_spinner=False, max_entries=32)
def _vt_strip(path: str, a: float, b: float, dur: float, cuts: tuple, marks: tuple) -> bytes:
    from src import ffmpeg_tools as F
    img = F.filmstrip(path, n=14, thumb_h=80, start=a, end=b, duration=dur, cuts=cuts, marks=marks)
    if img is None:
        return b""
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return buf.tobytes() if ok else b""


def ffmpeg_connect_panel() -> None:
    """Find FFmpeg, get it, or point to it — and see what it can do."""
    from src import ffmpeg_tools as F
    ff = _ff()
    if ff:
        cap = F.capabilities(ff)
        st.markdown(f"**FFmpeg {cap.get('version') or ''} is connected**")
        st.caption(f"`{ff}`")
        bits = [("Cut finder", cap.get("scdet")), ("MP4 (H.264)", cap.get("libx264")),
                ("WebM (VP9)", cap.get("libvpx-vp9")), ("Opus sound", cap.get("libopus"))]
        st.markdown('<div class="vt-chips">' + "".join(
            f'<span class="{"ok" if on else "warn"}">{"✓" if on else "–"} {n}</span>' for n, on in bits) + "</div>",
            unsafe_allow_html=True)
    else:
        st.markdown("**FFmpeg isn't connected yet**")
        st.caption("Everything still works with Alignner's built-in video reader, but FFmpeg is much faster, keeps "
                   "the sound in clips, and makes WebM and GIF. It's free and open source.")
    c1, c2 = st.columns(2)
    if c1.button("🔍 Look again", key="ff_find", **FULL):
        ss["ff_exe"] = F.find_ffmpeg(refresh=True) or ""
        st.cache_data.clear()
        st.rerun()
    if c2.button("⬇️ Get FFmpeg", key="ff_get", disabled=bool(ff), **FULL,
                 help="Downloads the official free build (from the FFmpeg-Builds project on GitHub) into "
                      "Alignner's own folder. Nothing is installed on the system."):
        bar = st.progress(0.0, "Getting FFmpeg…")
        try:
            ss["ff_exe"] = F.download_ffmpeg(progress=lambda f, m: bar.progress(min(1.0, f), m))
            st.cache_data.clear()
            st.rerun()
        except (F.FFmpegError, OSError) as e:
            st.error(f"Couldn't get FFmpeg: {e}")
    typed = st.text_input("Or where ffmpeg is", "", key="ff_path_in",
                          placeholder=r"C:\ffmpeg\bin\ffmpeg.exe")
    if typed.strip():
        p_ = typed.strip().strip('"')
        if p_ != ff:
            if Path(p_).is_file() and F.capabilities(p_).get("version"):
                F.remember(p_)
                ss["ff_exe"] = p_
                st.cache_data.clear()
                st.rerun()
            else:
                st.error("That isn't an FFmpeg Alignner can run.")


def _vt_parts(vf, info, k: str):
    """Which part of the video to use: the whole of it, your subject sections, or a start and an end.
    Returns (mode, [(start, end), …])."""
    from src import ffmpeg_tools as F
    secs = video_sections(vf)
    opts = ["all"] + (["sections"] if secs else []) + ["range"]
    labels = {"all": "Whole video", "sections": f"My {len(secs)} subject section{'s' if len(secs) != 1 else ''}",
              "range": "Set a start and an end"}
    mode = _choice("Part of the video to use", opts, f"{k}_use", default="sections" if secs else "all",
                   fmt=labels.get)
    dur = float(info.duration)
    if mode == "sections":
        parts = [(s_.start, s_.end) for s_ in secs]
    elif mode == "range":
        a, b = st.slider("Start and end", 0.0, dur, (0.0, dur), step=0.1, key=f"{k}_range",
                         format="%.1f s", label_visibility="collapsed")
        parts = [(a, b)]
        st.caption(f"From {F.clock(a)} to {F.clock(b)} · {F.clock(b - a)} long")
    else:
        parts = [(0.0, dur)]
    return mode, parts


def video_tools_panel(vf) -> None:
    """🎛️ Everything FFmpeg can do with this video, as buttons: pull frames the way you want, cut it into
    clips you can watch and download, or make a splat straight from it."""
    from src import ffmpeg_tools as F
    key = _video_key(vf)
    k = f"vt{zlib.crc32(key.encode()) & 0xFFFFFFFF:08x}"
    vp = str(_video_on_disk(vf))
    ff = _ff()
    try:
        info = _vt_probe(vp, ff)
    except Exception as e:  # noqa: BLE001
        st.warning(f"{vf.name}: couldn't read this video ({e}).")
        return
    if info.duration <= 0:
        st.warning(f"{vf.name}: couldn't read how long this video is.")
        return
    st.markdown(VT_CSS, unsafe_allow_html=True)
    with st.expander(f"🎛️ Video tools · {F.short_name(Path(vf.name).stem, 40)} · frames, clips, and a splat "
                     "straight from the video", expanded=bool(ss.get(f"{k}_open"))):
        chips = [f"⏱ <b>{F.clock(info.duration)}</b>", f"<b>{info.fps:.0f}</b> fps", f"<b>{info.frames:,}</b> frames",
                 f"<b>{info.width}×{info.height}</b>", "🔊 sound" if info.has_audio else "🔇 no sound",
                 f"{info.size_mb:.0f} MB" if info.size_mb else "", (info.codec or "").upper()]
        ff_chip = ('<span class="ok">⚡ FFmpeg connected</span>' if ff
                   else '<span class="warn">FFmpeg not connected · built-in reader</span>')
        st.markdown('<div class="vt-chips">' + "".join(f"<span>{c_}</span>" for c_ in chips if c_) + ff_chip
                    + "</div>", unsafe_allow_html=True)
        with _pop("🔌 FFmpeg: connected" if ff else "🔌 Connect FFmpeg"):
            ffmpeg_connect_panel()

        mode, parts = _vt_parts(vf, info, k)
        a0, b0 = min(x for x, _ in parts), max(y for _, y in parts)
        cuts = ss.get(f"{k}_cuts")
        strip = _vt_strip(vp, a0 if mode == "range" else 0.0, b0 if mode == "range" else info.duration,
                          float(info.duration), tuple(cuts or ()),
                          tuple(parts) if mode == "sections" else ())
        if strip:
            st.image(strip, **FULL)
        c1, c2, c3 = st.columns([1.3, 2, 3], vertical_alignment="bottom") if _ver >= (1, 36) else st.columns([1.3, 2, 3])
        sens = c2.slider("Cut finder sensitivity", 0, 100, 50, key=f"{k}_sens",
                         help="Higher finds softer cuts (fades, quick dissolves); lower finds only hard cuts.")
        if c1.button("✂️ Find the cuts", key=f"{k}_findcuts", **FULL,
                     help="Looks for where the video cuts from one shot to another (red ticks on the strip)."):
            with st.spinner("Looking for cuts…"):
                ss[f"{k}_cuts"] = _vt_cuts(vp, 0.0, float(info.duration), float(sens), ff)
            ss[f"{k}_open"] = True
            st.rerun()
        if cuts is not None:
            c3.caption(("No cuts: it's one continuous shot." if not cuts else
                        f"{len(cuts)} cut{'s' if len(cuts) != 1 else ''} at " + ", ".join(F.clock(c_) for c_ in cuts[:12])
                        + (" …" if len(cuts) > 12 else "")))

        t_fr, t_cl, t_sp = st.tabs(["🖼️ Frames", "✂️ Clips", "🧊 Video → splat"])
        with t_fr:
            _vt_frames_tab(vf, vp, info, ff, k, mode, parts)
        with t_cl:
            _vt_clips_tab(vf, vp, info, ff, k, mode, parts)
        with t_sp:
            video_splat_tab(vf, vp, info, ff, k, mode, parts)


def _vt_look(k: str, info, gif: bool = False):
    """Size, turn, mirror and trimmed edges: the same row for frames and clips."""
    from src import ffmpeg_tools as F
    l1, l2, l3 = st.columns([1.2, 2.2, 1])
    size = l1.selectbox("Size (longest side)", VT_SIZES, index=0 if not gif else VT_SIZES.index(480),
                        key=f"{k}_size", format_func=_vt_size_label,
                        help="Only ever makes the picture smaller, never blows it up.")
    with l2:
        turn = _choice("Turn", VT_TURNS, f"{k}_turn", fmt=_vt_turn_label,
                       help="For a phone video that comes out on its side.")
    mirror = l3.toggle("Mirror", False, key=f"{k}_mirror")
    with _pop("✂ Trim the edges"):
        st.caption("Cut a strip off each side, in % of the picture (black bars, a logo in a corner, a dashboard).")
        e1, e2, e3, e4 = st.columns(4)
        crop = (e1.number_input("Left %", 0, 45, 0, key=f"{k}_cl"), e2.number_input("Top %", 0, 45, 0, key=f"{k}_ct"),
                e3.number_input("Right %", 0, 45, 0, key=f"{k}_cr"), e4.number_input("Bottom %", 0, 45, 0, key=f"{k}_cb"))
    return int(size), int(turn), bool(mirror), tuple(float(x) for x in crop), F.output_size(info, crop, turn, size)


def _vt_frames_tab(vf, vp, info, ff, k, mode, parts) -> None:
    from src import ffmpeg_tools as F
    st.caption("Pull still frames the way you want them. Use them as Alignner's photos, or download them.")
    pick = _choice("How to pick frames", list(F.PICKS), f"{k}_pick", fmt=F.PICKS.get)
    r = F.FrameRecipe(pick=pick, name=F.short_name(Path(vf.name).stem, 24))
    p1, p2 = st.columns(2)
    if pick == "per_second":
        r.per_second = p1.select_slider("Frames per second", [0.25, 0.5, 1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 24, 30, 60],
                                        2, key=f"{k}_ps", format_func=lambda v: f"{v:g} a second")
    elif pick == "every":
        r.every = int(p1.number_input("Every Nth frame", 1, 1000, max(1, int(round(info.fps / 2))), key=f"{k}_every",
                                      help=f"This video has {info.fps:.0f} frames a second."))
    elif pick == "total":
        r.total = int(p1.number_input("How many frames", 3, 5000, 80, step=10, key=f"{k}_total"))
    elif pick == "per_shot":
        r.cut_sensitivity = float(ss.get(f"{k}_sens", 50))
        if ss.get(f"{k}_cuts") is None:
            p1.caption("Press ✂️ *Find the cuts* above first, or the cuts are found when you pull the frames.")
    elif pick == "all":
        n_all = sum(info.frames_between(a, b) for a, b in parts)
        p1.caption(f"Every single frame: {n_all:,} of them.")
    if pick != "all":
        r.best_of = p2.toggle("Sharpest frame of each stretch", True, key=f"{k}_best",
                              help="Instead of the exact frame on the beat, takes the sharpest frame near it. "
                                   "Best for photogrammetry.")
    s1, s2 = st.columns(2)
    r.skip_blurry = int(s1.slider("Skip blurry frames", 0, 100, 0, 5, key=f"{k}_blur",
                                  format="%d", help="0 = keep them all. Higher drops more of the blurry ones "
                                                    "(compared with the rest of this video)."))
    r.skip_repeats = int(s2.slider("Skip repeats (camera standing still)", 0, 100, 0, 5, key=f"{k}_rep",
                                   help="0 = keep them all. Higher drops frames that look almost the same as the "
                                        "one before."))
    r.size, r.turn, r.mirror, r.crop, (ow, oh) = _vt_look(k, info)
    f1, f2, f3 = st.columns([1, 1.5, 2])
    with f1:
        r.fmt = _choice("Format", ["jpg", "png"], f"{k}_fmt", fmt=str.upper)
    if r.fmt == "jpg":
        r.quality = int(f2.slider("JPG quality", 60, 100, 95, key=f"{k}_q"))
    r.name = F.short_name(f3.text_input("File names start with", r.name, key=f"{k}_name"), 24)
    cuts = ss.get(f"{k}_cuts")
    est = sum(F.estimate(info, F.FrameRecipe.from_dict({**r.to_dict(), "start": a, "end": b}),
                         [c_ for c_ in (cuts or ()) if a < c_ < b]) for a, b in parts)
    if pick == "per_shot" and cuts is None:
        est = len(parts)
    if pick == "total":
        est = min(est, r.total)
    per = (ow * oh * (0.45 if r.fmt == "png" else 0.12 + 0.25 * (r.quality - 60) / 40))
    st.markdown('<div class="vt-big">'
                f'<div><small>Frames</small><b>≈ {est:,}</b></div>'
                f'<div><small>Each picture</small><b>{ow}×{oh}</b></div>'
                f'<div><small>All together</small><b>≈ {max(0.1, est * per / 1e6):,.0f} MB</b></div>'
                f'<div><small>Engine</small><b>{"FFmpeg" if ff else "Built-in"}</b></div></div>',
                unsafe_allow_html=True)
    if est > 3000:
        st.warning(f"That's {est:,} frames. Alignner works best with 40–300 per object.")
    sig = json.dumps([r.to_dict(), parts, cuts, ff])
    made = ss.get(f"{k}_frames")
    if st.button(f"▶️ Pull {est:,} frames", type="primary", key=f"{k}_pull", disabled=est <= 0):
        out_ = Path(work_dir.make(prefix="alignner_frames_")) / r.name
        bar = st.progress(0.0, "Starting…")
        t0 = time.time()
        try:
            got = F.pull_parts(vp, r, parts, str(out_), info=info, cuts=cuts, ff=ff,
                               progress=lambda f, m: bar.progress(min(1.0, max(0.0, f)), m))
        except F.FFmpegError as e:
            st.error(str(e))
        else:
            got["seconds"], got["dir"], got["sig"] = time.time() - t0, str(out_), sig
            ss[f"{k}_frames"] = made = got
            ss.pop(f"{k}_frames_zip", None)
            ss[f"{k}_open"] = True
        bar.empty()
    if made and Path(made["dir"]).exists():
        paths = [p_ for p_ in made["paths"] if Path(p_).exists()]
        skipped = []
        if made["blurry"]:
            skipped.append(f"{made['blurry']} blurry")
        if made["repeats"]:
            skipped.append(f"{made['repeats']} repeats")
        st.success(f"{len(paths)} frames in {made['seconds']:.1f} s" + (f" · skipped {', '.join(skipped)}" if skipped else "")
                   + ("" if made.get("sig") == sig else " · *the settings changed since; pull again to use them*"))
        show = paths if len(paths) <= 24 else [paths[int(i * (len(paths) - 1) / 23)] for i in range(24)]
        cols = st.columns(8)
        for i, p_ in enumerate(show):
            cols[i % 8].markdown(f'<div class="thumb"><img src="data:image/jpeg;base64,{thumb_b64(p_, 200)}">'
                                 f'<div class="name">{Path(p_).name.split("_")[-1].rsplit(".", 1)[0]}</div></div>',
                                 unsafe_allow_html=True)
        if len(paths) > 24:
            st.caption(f"24 of the {len(paths)} frames, spread through them.")
        u1, u2, u3, u4 = st.columns(4)
        if u1.button("➕ Use as Alignner's photos", type="primary", key=f"{k}_use_new", **FULL,
                     help="Replaces what's in ① Inputs with these frames. Then go to ② Align."):
            _vt_to_inputs(paths, replace=True)
            st.rerun()
        if u2.button("➕ Add to the photos", key=f"{k}_use_add", disabled=not ss.get("inputs"), **FULL,
                     help="Keeps the photos already loaded and adds these."):
            _vt_to_inputs(paths, replace=False)
            st.rerun()
        if f"{k}_frames_zip" in ss:
            u3.download_button("⬇️ Download (.zip)", ss[f"{k}_frames_zip"], f"{r.name}_frames.zip", "application/zip",
                               key=f"{k}_frames_dl", **FULL)
        elif u3.button("📦 Make a .zip", key=f"{k}_frames_mkzip", **FULL):
            buf_ = io.BytesIO()
            with zipfile.ZipFile(buf_, "w", zipfile.ZIP_STORED) as z_:
                for p_ in paths:
                    z_.write(p_, Path(p_).name)          # no folders inside: short paths that Windows opens
            ss[f"{k}_frames_zip"] = buf_.getvalue()
            st.rerun()
        if DESKTOP and u4.button("📂 Save to a folder", key=f"{k}_frames_save", **FULL):
            dst_ = save_folder(f"{r.name}_frames")
            for p_ in paths:
                shutil.copy2(p_, dst_ / Path(p_).name)
            open_folder(dst_)
            st.caption(f"Saved in {dst_}")
        if made.get("command"):
            if st.toggle("Show the FFmpeg command", False, key=f"{k}_showcmd"):
                st.code(made["command"], language="bash")


def _vt_to_inputs(paths, replace: bool) -> None:
    """Frames from the video tools become ① Inputs, as if they had been loaded there."""
    if replace or not ss.get("workdir") or not ss.get("inputs"):
        tmp = Path(work_dir.make(prefix="alignner_"))
        ss["workdir"] = str(tmp)
        old = []
        ss["section_boxes"] = {}
    else:
        tmp = Path(ss["workdir"])
        old = list(ss.get("inputs", []))
    src = tmp / "input"
    src.mkdir(parents=True, exist_ok=True)
    new = []
    for p_ in paths:
        dst = src / Path(p_).name
        if dst.exists() and str(dst) not in old:
            dst = src / f"{dst.stem}_{len(old) + len(new)}{dst.suffix}"
        if not dst.exists():
            shutil.copy2(p_, dst)
        if str(dst) not in old:
            new.append(str(dst))
    ss["inputs"] = old + new
    thumbs = dict(ss.get("thumbs", {})) if old else {}
    thumbs.update(thumbs_for(new))
    ss["thumbs"] = thumbs
    ss.pop("photo_boxes", None); ss.pop("pbox_cuts", None); ss.pop("frames_zip", None)
    for k_ in ("rec", "rec_aligned", "out_dir"):
        ss.pop(k_, None)
    ss["vt_note"] = f"{len(new)} frames {'are now' if replace else 'added to'} Alignner's photos. Go to ② Align."


def _vt_clips_tab(vf, vp, info, ff, k, mode, parts) -> None:
    from src import ffmpeg_tools as F
    st.caption("Cut the video into clips you can watch here and download, with short names Windows opens.")
    cuts = ss.get(f"{k}_cuts")
    if mode == "sections":
        split = "sections"
        st.caption(f"One clip for each of your {len(parts)} subject sections.")
    else:
        split = _choice("Split it", ["one", "cuts", "every"], f"{k}_split", fmt=F.SPLITS.get)
    r = F.ClipRecipe(split=split, name=F.short_name(Path(vf.name).stem, 24),
                     start=parts[0][0] if mode != "sections" else 0.0,
                     end=parts[0][1] if mode != "sections" else 0.0,
                     sections=list(parts) if mode == "sections" else [],
                     cut_sensitivity=float(ss.get(f"{k}_sens", 50)))
    if split == "every":
        r.every_s = float(st.select_slider("Clip length", [1, 2, 3, 5, 10, 15, 20, 30, 45, 60, 90, 120], 10,
                                           key=f"{k}_every_s", format_func=lambda v: f"{v} s"))
    g1, g2 = st.columns([2, 1])
    with g1:
        r.fmt = _choice("Format", list(F.FORMATS), f"{k}_cfmt", fmt=F.FORMATS.get)
    with g2:
        r.speed = float(_choice("Speed", [0.25, 0.5, 1.0, 1.5, 2.0, 4.0], f"{k}_speed", default=1.0,
                                fmt=lambda v: f"{v:g}×", disabled=r.fmt == "m4a" and not info.has_audio))
    if r.fmt != "m4a":
        r.size, r.turn, r.mirror, r.crop, (ow, oh) = _vt_look(f"{k}_c", info, gif=r.fmt == "gif")
        h1, h2, h3 = st.columns(3)
        r.sound = h1.toggle("Keep the sound", info.has_audio and r.fmt != "gif", key=f"{k}_sound",
                            disabled=not info.has_audio or r.fmt == "gif" or not ff,
                            help="Needs FFmpeg." if not ff else ("This video has no sound." if not info.has_audio else None))
        r.quality = int(h2.slider("Quality (smaller file ↔ better picture)", 0, 100, 70, 5, key=f"{k}_cq"))
        fps_opts = [0, 60, 30, 24, 15, 12, 10] if r.fmt != "gif" else [12, 15, 10, 8, 20, 24]
        r.fps_cap = int(h3.selectbox("Frame rate", fps_opts, key=f"{k}_cfps",
                                     format_func=lambda v: "As filmed" if not v else f"{v} fps"))
    elif not info.has_audio:
        st.warning("This video has no sound.")
    r.name = F.short_name(st.text_input("File names start with", r.name, key=f"{k}_cname"), 24)
    try:
        want = F.clip_parts(info, r, [c_ for c_ in (cuts or ()) if r.start < c_ < (r.end or info.duration)])
    except F.FFmpegError as e:
        st.warning(str(e))
        return
    if split == "cuts" and cuts is None:
        st.caption("The cuts are found when you press the button (or press ✂️ *Find the cuts* above to see them first).")
    elif want:
        st.markdown('<div class="vt-chips">' + "".join(
            f"<span>{i + 1} · {F.clock(a)}–{F.clock(b)}</span>" for i, (a, b) in enumerate(want[:16]))
            + (f"<span>+{len(want) - 16} more</span>" if len(want) > 16 else "") + "</div>", unsafe_allow_html=True)
    if not ff and r.fmt in ("webm", "gif", "m4a"):
        st.info("WebM, GIF and sound-only need FFmpeg: connect it with 🔌 FFmpeg above. MP4 works without it.")
    label = (f"✂️ Cut {len(want)} clip{'s' if len(want) != 1 else ''}" if not (split == "cuts" and cuts is None)
             else "✂️ Find the cuts and cut the clips")
    if st.button(label, type="primary", key=f"{k}_cut", disabled=(not ff and r.fmt in ("webm", "gif", "m4a"))):
        out_ = Path(work_dir.make(prefix="alignner_clips_")) / r.name
        bar = st.progress(0.0, "Starting…")
        t0 = time.time()
        try:
            got = F.make_clips(vp, r, str(out_), info=info, cuts=cuts, ff=ff,
                               progress=lambda f, m: bar.progress(min(1.0, max(0.0, f)), m))
        except F.FFmpegError as e:
            st.error(str(e))
        else:
            cmd = ""
            if ff and want:
                try:
                    cmd = F.describe(F.clip_command(ff, info, want[0][0], want[0][1], r, str(Path(got[0]).name)))
                except F.FFmpegError:
                    pass
            ss[f"{k}_clips"] = {"paths": got, "seconds": time.time() - t0, "fmt": r.fmt, "name": r.name,
                                "command": cmd}
            ss.pop(f"{k}_clips_zip", None)
            ss[f"{k}_open"] = True
        bar.empty()
    made = ss.get(f"{k}_clips")
    if made:
        paths = [p_ for p_ in made["paths"] if Path(p_).exists()]
        if not paths:
            return
        mb = sum(Path(p_).stat().st_size for p_ in paths) / 1e6
        st.success(f"{len(paths)} clip{'s' if len(paths) != 1 else ''} · {mb:.1f} MB · made in {made['seconds']:.1f} s. "
                   + ("Play them right here." if len(paths) > 1 else "Play it right here."))
        cols = st.columns(2 if len(paths) > 1 else 1)
        for i, p_ in enumerate(paths[:12]):
            with cols[i % len(cols)]:
                ext = Path(p_).suffix.lower()
                if ext == ".gif":
                    st.image(p_, **FULL)
                elif ext == ".m4a":
                    st.audio(p_)
                else:
                    st.video(p_)
                d1, d2 = st.columns([3, 1])
                d1.caption(f"`{Path(p_).name}` · {Path(p_).stat().st_size / 1e6:.1f} MB")
                d2.download_button("⬇️", Path(p_).read_bytes(), Path(p_).name, key=f"{k}_clipdl_{i}",
                                   help=f"Download {Path(p_).name}")
        if len(paths) > 12:
            st.caption(f"The first 12 of {len(paths)} play here; the .zip has them all.")
        z1, z2 = st.columns(2)
        if f"{k}_clips_zip" in ss:
            z1.download_button(f"⬇️ All {len(paths)} clips (.zip)", ss[f"{k}_clips_zip"], f"{made['name']}_clips.zip",
                               "application/zip", key=f"{k}_clips_dl", type="primary", **FULL)
        elif z1.button("📦 Make a .zip of them all", key=f"{k}_clips_mkzip", **FULL):
            buf_ = io.BytesIO()
            with zipfile.ZipFile(buf_, "w", zipfile.ZIP_STORED) as z_:
                for p_ in paths:
                    z_.write(p_, Path(p_).name)
            ss[f"{k}_clips_zip"] = buf_.getvalue()
            st.rerun()
        if DESKTOP and z2.button("📂 Save to a folder", key=f"{k}_clips_save", **FULL):
            dst_ = save_folder(f"{made['name']}_clips")
            for p_ in paths:
                shutil.copy2(p_, dst_ / Path(p_).name)
            open_folder(dst_)
            st.caption(f"Saved in {dst_}")
        if made.get("command") and st.toggle("Show the FFmpeg command", False, key=f"{k}_cshowcmd"):
            st.code(made["command"], language="bash")


VS_STEPS = {"Quick look · 5,000": 5_000, "Standard · 30,000": 30_000, "Long · 50,000": 50_000}


def video_splat_tab(vf, vp, info, ff, k, mode, parts) -> None:
    """Throw the video in, get a splat: frames → line up → Brush-ready folder → Brush → clean."""
    from src import video_splat as VS, brush_run
    from src.sections import Section
    st.caption("One button from video to splat: Alignner pulls the frames, lines them up, writes the folder Brush "
               "reads and trains the splat in Brush on this computer. It works when the camera moves round the "
               "subject; a video that only walks past it gives a splat of the side it saw.")
    job = VS.get(_live_id())
    other = VS.running()
    mine = job is not None and job.video_path == vp
    if job is not None and not mine and not job.running:
        job = None
    if mine or (job is not None and job.running):
        if not mine:
            st.info(f"Another video is being made into a splat ({Path(job.video_path).name}). Its progress shows "
                    "under that video.")
            return
        video_splat_progress(vp)
        return
    w1, w2 = st.columns(2)
    with w1:
        how = _choice("Frames", ["smart", "recipe"], f"{k}_vs_how",
                      fmt={"smart": "Alignner picks (best)", "recipe": "My 🖼️ Frames settings"}.get,
                      help="Alignner picks by how far the camera moved, sharpest first, and skips pauses. "
                           "Or use exactly what you set in the 🖼️ Frames tab.")
    with w2:
        q = _choice("Line-up quality", list(PRESETS), f"{k}_vs_q", default=preset)
    if how == "smart":
        target = st.slider("Frames to use", 12, 300, int(max_frames), key=f"{k}_vs_n",
                           help="36–80 is plenty for a walk round one object; more for a big scene.")
    if "brush_exe" not in ss:
        ss["brush_exe"] = brush_run.find_brush()
    exe = ss.get("brush_exe")
    fit = brush_fit_control(f"{k}_fit")
    tag = f"{k}_vs_{fit['tier']}_{fit['preset']}"
    lengths = VS_STEPS if fit["classic_steps"] else {
        f"{p['preset_label']} · {p['steps']:,}": p["steps"] for p in
        (hw_tier.settings(fit["tier"], n, fit["ram_gb"], fit["threads"]) for n in hw_tier.config()["presets"])}
    usual = next((n for n, v in lengths.items() if v == fit["steps"]), None)
    sizes = sorted({960, 1280, 1600, 1920, fit["max_resolution"]})
    b1, b2 = st.columns([2, 1])
    with b1:
        steps_label = _choice("Brush training", list(lengths), f"{tag}_steps", default=usual,
                              help="More steps give a sharper splat and take longer. Without a graphics card, "
                                   "start with Quick look.")
    with b2:
        res_px = st.selectbox("Photo size for Brush", sizes, index=sizes.index(fit["max_resolution"]), key=f"{tag}_res",
                              format_func=lambda v: f"up to {v}px")
    o1, o2 = st.columns(2)
    clean = o1.toggle("Clean the splat afterwards", True, key=f"{k}_vs_clean",
                      help="Needles trimmed, haze and floaters removed (like ⑦). The untouched one is kept too.")
    no_gpu = fit["cpu"] and not fit["auto"]
    use_brush = o2.toggle("Train in Brush", bool(exe) and not no_gpu, key=f"{k}_vs_brush{'_cpu' if no_gpu else ''}",
                          disabled=not exe or no_gpu,
                          help="Off: stop at the Brush-ready folder (download it, or train it later in ⑤).")
    if not exe:
        st.info("Brush isn't found on this computer yet, so this stops at the Brush-ready folder. Get it here, "
                "or point to it in ⑤ Export.")
        if st.button("⬇️ Get Brush", key=f"{k}_vs_getbrush"):
            bar = st.progress(0.0, "Downloading Brush…")
            try:
                ss["brush_exe"] = brush_run.download_brush(progress=lambda f, m: bar.progress(min(1.0, f), m))
                ss.pop("brush_info", None)
                st.rerun()
            except brush_run.BrushError as e:
                st.error(str(e))
    from src import brush_job
    busy = brush_job.running() is not None and use_brush
    if busy:
        st.warning("Brush is training something else right now. Stop it in ⑤ first, or turn off *Train in Brush*.")
    if st.button("🚀 Make a splat from this video", type="primary", key=f"{k}_vs_go", disabled=busy or other is not None,
                 **FULL) and not cpu_busy():
        frames = ({"how": "smart", "target": int(target),
                   "mode": {"Auto-detect": "auto", "Camera moves round it": "orbit", "Object spins (turntable)": "turntable",
                            "Edited video (reviews, ads)": "footage"}[video_mode],
                   "subject": bool(keep_subject),
                   "sections": [Section(a, b).to_dict() for a, b in parts] if mode != "all" else [],
                   "removals": [x.to_dict() for x in video_removals(vf)]}
                  if how == "smart" else
                  {"how": "recipe", "recipe": _vt_frames_recipe(k, vf, info).to_dict(), "parts": parts,
                   "cuts": ss.get(f"{k}_cuts")})
        al = dict(PRESETS[q])
        al.update(exhaustive_limit=exhaustive_limit, sequential_window=window, focal_px=focal or None,
                  affine={"Auto": "auto", "On": True, "Off": False}[wide],
                  per_image_lens={"Auto": "auto", "On": True, "Off": False}[mixed])
        opts = {"frames": frames, "align": al, "export": {"brush_points": fit["start_points"], "even_colour": True},
                "brush": ({"exe": exe, "steps": lengths[steps_label], "max_resolution": int(res_px), "clean": clean,
                           "plan": fit}
                          if use_brush and exe else None)}
        work = Path(work_dir.make(prefix="alignner_vsplat_"))
        try:
            VS.start(_live_id(), vp, str(work), opts)
            ss[f"{k}_open"] = True
            ss.pop("vs_adopted", None)
            st.rerun()
        except RuntimeError as e:
            st.error(str(e))
    done = ss.get("vs_done")
    if done and done.get("video") == vp:
        video_splat_result(done, k)


def _vt_frames_recipe(k: str, vf, info):
    """The Frames tab's settings as they stand (for Video → splat)."""
    from src import ffmpeg_tools as F
    g = lambda n, d: ss.get(f"{k}_{n}", d)  # noqa: E731
    pick = g("pick__last", None) or g("pick", "per_second") or "per_second"
    return F.FrameRecipe(pick=pick, per_second=float(g("ps", 2)), every=int(g("every", 15)), total=int(g("total", 80)),
                         best_of=bool(g("best", True)), skip_blurry=int(g("blur", 0)), skip_repeats=int(g("rep", 0)),
                         size=int(g("size", 0)), turn=int(g("turn__last", 0) or 0), mirror=bool(g("mirror", False)),
                         crop=(float(g("cl", 0)), float(g("ct", 0)), float(g("cr", 0)), float(g("cb", 0))),
                         fmt="jpg", quality=95, name=F.short_name(Path(vf.name).stem, 24),
                         cut_sensitivity=float(g("sens", 50)))


def _vs_stage_html(job) -> str:
    from src.video_splat import STAGES
    out = []
    for key_, label in STAGES:
        s_ = job.state.get(key_, "waiting")
        mark = {"done": "✓ ", "running": "● ", "failed": "✕ ", "stopped": "■ "}.get(s_, "")
        secs = job.seconds.get(key_)
        tail = f" · {secs:.0f}s" if secs and s_ == "done" else ""
        out.append(f'<span class="{s_}">{mark}{label}{tail}</span>')
    return '<div class="vt-stages">' + "".join(out) + "</div>"


@st.fragment(run_every=2)
def video_splat_progress(vp: str) -> None:
    """Where the video → splat run stands, refreshed on its own; only Stop ends it."""
    from src import video_splat as VS
    job = VS.get(_live_id())
    if job is None or job.video_path != vp:
        return
    st.markdown(_vs_stage_html(job), unsafe_allow_html=True)
    if job.running:
        c1, c2 = st.columns([5, 1])
        el = time.time() - job.started
        c1.progress(job.fraction, f"{job.message} · {int(el // 60)}:{int(el % 60):02d}")
        if c2.button("⏹ Stop", key="vs_stop", help="Stops after the current step. What's made so far is kept.", **FULL):
            job.stop()
        if job.stage == "brush" and bool(st.get_option("server.enableStaticServing")):
            from src import splat_live
            splat_studio(key="vs_studio", base=splat_live.url(job.live_id, ""), cams=[], height=420, sh=3, start=0)
        st.caption("This keeps going while you use the rest of Alignner; only Stop ends it.")
        return
    if not ss.get("vs_adopted"):
        _adopt_video_splat(job)
        ss["vs_adopted"] = True
        VS.forget(job.live_id)
        st.rerun()


def _adopt_video_splat(job) -> None:
    """Bring a finished run into the rest of Alignner: its frames in ①, the line-up in ②–④, the export
    in ⑤ and Brush's splat, so you can carry on from any step."""
    res = job.result or {}
    done = {"video": job.video_path, "error": job.error, "seconds": dict(job.seconds), "state": dict(job.state),
            "frames": res.get("frames_info"), "stats": {}, "brush": None, "out_dir": res.get("out_dir")}
    paths = res.get("paths") or []
    if paths:
        ss["inputs"] = paths
        ss["section_boxes"] = res.get("boxes") or {}
        ss["thumbs"] = thumbs_for(paths)
        ss["workdir"] = res["work_dir"]
        ss.pop("photo_boxes", None); ss.pop("pbox_cuts", None); ss.pop("frames_zip", None)
        for k_ in ("rec", "rec_aligned", "out_dir"):
            ss.pop(k_, None)
    rec = res.get("rec")
    if rec is not None:
        set_rec(rec, str(Path(res["work_dir"]) / "colmap"))
        s_ = res.get("stats") or {}
        done["stats"] = {"placed": s_.get("registered"), "of": len(paths), "points": s_.get("points"),
                         "error": s_.get("mean_reproj_error")}
    out = res.get("out_dir")
    if out and Path(out).exists():
        out = Path(out)
        ss["export_zip"] = zip_folder(out)
        ss["export_ply"] = (out / "sparse_points.ply").read_bytes()
        ss["export_info"] = res.get("export_info") or {}
        if (out / "brush_points.ply").exists():
            ss["export_brush"] = (out / "brush_points.ply").read_bytes()
        ss.pop("export_sig", None)
    b = res.get("brush")
    if b and Path(b.get("ply", "")).exists():
        ss["brush_out"] = b
        done["brush"] = b
    ss["vs_done"] = done


def video_splat_result(done: dict, k: str) -> None:
    from src.video_splat import STAGES
    if done.get("error"):
        (st.warning if done["error"] == "Stopped." else st.error)(
            "Stopped. What was made before is kept below." if done["error"] == "Stopped." else done["error"])
    st.markdown('<div class="vt-stages">' + "".join(
        f'<span class="{done["state"].get(k_, "waiting")}">'
        f'{"✓ " if done["state"].get(k_) == "done" else ""}{lab}'
        f'{" · %.0fs" % done["seconds"][k_] if done["seconds"].get(k_) and done["state"].get(k_) == "done" else ""}</span>'
        for k_, lab in STAGES) + "</div>", unsafe_allow_html=True)
    fr, s_, b = done.get("frames") or {}, done.get("stats") or {}, done.get("brush")
    tiles = [("Frames", f"{fr.get('kept', 0):,}" if fr else "–"),
             ("Placed", f"{s_.get('placed') or 0} of {s_.get('of') or 0}" if s_ else "–"),
             ("3D points", f"{s_.get('points') or 0:,}" if s_ else "–")]
    if b:
        tiles.append(("Splats", f"{(b.get('splats_clean') or b.get('splats') or 0):,}"))
    tot = done["seconds"].get("total")
    if tot:
        tiles.append(("Took", f"{int(tot // 60)} min {int(tot % 60)} s"))
    st.markdown('<div class="vt-big">' + "".join(f"<div><small>{a}</small><b>{v}</b></div>" for a, v in tiles)
                + "</div>", unsafe_allow_html=True)
    if b:
        if b.get("stopped"):
            st.warning(f"Stopped at step {b['steps']:,}. This is Brush's last save; train it longer from ⑤.")
        if b.get("note"):
            st.info(b["note"])
        pics = [(p_, n_) for p_, n_ in (b.get("pictures") or []) if Path(p_).exists()]
        if pics:
            st.caption("The frame │ the splat Brush made, seen from the same camera")
            for p_, n_ in pics[:3]:
                st.image(p_, caption=n_, **FULL)
        d1, d2, d3 = st.columns(3)
        d1.download_button("⬇️ The splat (.ply)", Path(b["ply"]).read_bytes(), "video_splat.ply", type="primary",
                           key=f"{k}_vs_dl", **FULL)
        if b.get("clean") and Path(b.get("raw", "")).exists() and b["raw"] != b["ply"]:
            d2.download_button("⬇️ Untouched splat (.ply)", Path(b["raw"]).read_bytes(), "video_splat_raw.ply",
                               key=f"{k}_vs_dlraw", **FULL)
        if DESKTOP and d3.button("📂 Save to a folder", key=f"{k}_vs_save", **FULL):
            dst_ = save_folder("video_splat")
            shutil.copy2(b["ply"], dst_ / "video_splat.ply")
            open_folder(dst_)
            st.caption(f"Saved in {dst_}")
    if done.get("out_dir") and ss.get("export_zip"):
        st.download_button("⬇️ Brush-ready folder (.zip)", ss["export_zip"], "alignner_colmap.zip", "application/zip",
                           key=f"{k}_vs_dlcolmap")
    st.caption("Everything is carried into the other tabs: the frames in ①, the line-up in ②–④, the folder and "
               "the splat in ⑤, so you can look, fix and train it longer from there.")


def photo_box_picker(paths) -> None:
    """Draw a box (or a lasso) round the object on plain photos, for *Line up the object only*.
    Kept in ss["photo_boxes"] as {photo: (x0, y0, x1, y1) in its own pixels}."""
    from src import photo_boxes as pb
    drawn = ss.setdefault("photo_boxes", {})
    for k_ in [k_ for k_ in drawn if k_ not in set(paths)]:
        drawn.pop(k_)
    names = [Path(x).name for x in paths]
    if not names:
        return
    st.markdown("**Select the object** on your photos")
    st.caption("Drag a box, draw a lasso or paint with the brush over the object, or over the part on a "
               "close-up (a headlight, a wheel). The photo stays whole: your selection only tells Alignner "
               "what to line up. One photo per setup is often enough. If a photo comes back *not found*, "
               "select on that one too; when the photos are far apart (a turntable, a few angles, "
               "close-ups), select on every one.")
    auto_cut_panel(paths)
    pick = st.selectbox("Photo", names, key="pbox_pick",
                        format_func=lambda n: ("✓ " if paths[names.index(n)] in drawn else "") + n)
    path = paths[names.index(pick)]
    img, s = pb.shown(path)
    if img is None:
        st.warning(f"Couldn't open {pick}.")
        return
    h_, w_ = img.shape[:2]
    full_w, full_h = round(w_ / s), round(h_ / s)
    fig = go.Figure(go.Image(z=img))
    if drawn.get(path) is not None:
        from src.masking import is_lasso
        sh_ = drawn[path]
        if is_lasso(sh_):
            fig.add_shape(type="path", line=dict(color="#ffa500", width=3),
                          path="M " + " L ".join(f"{x * s:.1f},{y * s:.1f}" for x, y in sh_) + " Z")
        else:
            x0, y0, x1, y1 = (v * s for v in sh_)
            fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="#ffa500", width=3))
    tool = st.radio("Draw with", ["Box", "Lasso", "Brush"], horizontal=True, key="pbox_draw",
                    help="Box: drag round the object. Lasso: draw freehand close round it; only what is "
                         "inside your line is kept. Brush: paint green over the object and red over what "
                         "isn't (floor, building, people); a few rough strokes are enough, and you can "
                         "paint over a box or lasso to fix it.")
    lasso_on = tool == "Lasso"
    shape = None
    if tool != "Brush":
        fig.update_layout(dragmode="lasso" if lasso_on else "select", margin=dict(l=0, r=0, t=0, b=0),
                          height=int(min(620, h_ * 0.9)), xaxis=dict(visible=False), yaxis=dict(visible=False))
        ev = st.plotly_chart(fig, key=f"pbox_{zlib.crc32(path.encode())}_{int(lasso_on)}", on_select="rerun",
                             selection_mode=("box", "lasso"), **FULL)
        try:
            sel_ = ev.selection if ev else None
            la = sel_.lasso[-1] if sel_ and sel_.lasso else None
            bx = sel_.box[-1] if sel_ and sel_.box else None
            if la:
                shape = pb.lasso_from_selection(la.get("x", []), la.get("y", []), s, (full_w, full_h))
            elif bx:
                shape = pb.from_selection(bx["x"], bx["y"], s, (full_w, full_h))
        except (AttributeError, KeyError, IndexError, TypeError):
            shape = None
    b1_, b2_, b3_ = st.columns(3)
    if tool != "Brush" and b1_.button("✅ Use this selection", type="primary", disabled=shape is None,
                                      key="pbox_use", help="Keeps what you drew for this photo and shows below "
                                                           "what will be lined up"):
        drawn[path] = shape
        st.rerun()
    strokes_all = ss.setdefault("photo_strokes", {})
    if b2_.button("Remove", disabled=path not in drawn, key="pbox_del"):
        drawn.pop(path, None)
        strokes_all.pop(path, None)
        (ss.get("photo_auto") or {}).pop(path, None)
        st.rerun()
    if b3_.button("Clear all", disabled=not drawn, key="pbox_clear"):
        drawn.clear()
        strokes_all.clear()
        (ss.get("photo_auto") or {}).clear()
        st.rerun()
    crc = zlib.crc32(path.encode())
    own_alpha = pb._own_alpha(path, 900) is not None
    auto_ = auto_mask(path)
    rgba = None
    if path in drawn or own_alpha or auto_ is not None:
        cache = ss.setdefault("pbox_cuts", {})
        strokes = photo_strokes(path)
        ck = (path, repr(drawn.get(path)), len(strokes), repr(strokes[-1:]), (ss.get("photo_auto") or {}).get(path),
              brush_exact())
        if ck not in cache:
            with st.spinner("Cutting it out…"):
                cache[ck] = pb.cutout(path, drawn.get(path), strokes=strokes or None, base=auto_,
                                      exact=brush_exact())
        rgba = cache[ck]
        if rgba is None:
            st.warning("Nothing could be selected from that. Draw a little wider round it, or paint the object "
                       "green with the brush, and try again.")
        else:
            if tool != "Brush":                      # the brush shows the selection on its own picture
                st.image(pb.highlight(rgba), caption="What will be lined up (the photo stays whole; dimmed = "
                         "not used)"
                         + (" · found automatically" if auto_ is not None and drawn.get(path) is None else "")
                         + (f" · {len(strokes)} brush stroke{'s' if len(strokes) != 1 else ''}" if strokes else ""),
                         **FULL)
            st.download_button("⬇️ Download the selection as a cut-out (.png)", pb.png_bytes(rgba),
                               f"{Path(path).stem}_cutout.png", "image/png", key=f"pbox_dl_{crc}")
            if own_alpha and path not in drawn:
                drawn[path] = None                   # already a cut-out: counts as selected
    if tool == "Brush":
        st.toggle("Keep exactly what I paint", value=brush_exact(), key=f"brush_exact_w_{crc}",
                  on_change=lambda k_=f"brush_exact_w_{crc}": ss.__setitem__("brush_exact", bool(ss[k_])),
                  help="On: whatever you paint green stays and whatever you paint red goes, and nothing else "
                       "is trimmed or added by itself. A spot you ring with green is kept inside too. "
                       "Off: Alignner also follows the photo's colours and edges round your strokes.")
        if brush_exact():
            st.caption("Paint green over the object and red over what isn't (building, floor, people), then "
                       "press Apply. Only your paint decides: green is always selected, red never is, nothing "
                       "is trimmed by itself. Ring a part with green to select everything inside it. Turn this "
                       "off to select with a few rough strokes.")
        else:
            st.caption("Paint a few rough strokes: green over the object and red over what isn't (building, "
                       "floor, people), then press Apply. Alignner follows the photo's colours and edges from "
                       "your strokes; the dimmed part is not used. Paint again and Apply again to fix what's "
                       "left.")
        mask_img = None
        if rgba is not None:
            mask_img = _data_url(np.where(rgba[..., 3] > 127, 255, 0).astype(np.uint8), ".png")
        ev_ = mask_brush(image=_data_url(img[:, :, ::-1]), mask=mask_img, key=f"brush_{crc}", default=None)
        seen = ss.setdefault("photo_stroke_ids", set())
        if ev_ and ev_.get("id") and ev_["id"] not in seen and ev_.get("key") == f"brush_{crc}":
            seen.add(ev_["id"])
            new_ = pb.strokes_to_photo(ev_.get("strokes") or [], s)
            if new_:
                strokes_all.setdefault(path, []).extend(new_)
                ss.setdefault("photo_stroke_groups", {}).setdefault(path, []).append(len(new_))
                if path not in drawn:
                    drawn[path] = None           # brush alone: the strokes say what the object is
                st.rerun()
        u1_, u2_ = st.columns(2)
        groups = ss.setdefault("photo_stroke_groups", {}).get(path) or []
        if u1_.button("↶ Undo the last Apply", disabled=not groups, key=f"brush_undo_{crc}"):
            k_ = groups.pop()
            del strokes_all[path][-k_:]
            if not strokes_all[path]:
                strokes_all.pop(path)
                if drawn.get(path, 0) is None and not own_alpha and auto_ is None:
                    drawn.pop(path, None)
            st.rerun()
        if u2_.button("Clear the brush strokes", disabled=not photo_strokes(path), key=f"brush_clear_{crc}"):
            strokes_all.pop(path, None)
            ss["photo_stroke_groups"].pop(path, None)
            if drawn.get(path, 0) is None and not own_alpha and auto_ is None:
                drawn.pop(path, None)
            st.rerun()
    if drawn:
        st.caption(f"Selected on {len(drawn)} photo{'s' if len(drawn) != 1 else ''}: "
                   + ", ".join(Path(k_).name for k_ in drawn))


ANGLE_HELP = ("0 = front, 90 = side, 180 = rear, 270 = the other side, in between as shot (45 = front "
              "three-quarter). Only one side is needed: the mirror makes the other. For a turntable or a car "
              "that turns in front of a fixed camera, give the angle the car had turned to.")


def shot_angle_panel(paths) -> None:
    """Place photos by their shot angle: for turntable / studio sets that features can't line up.
    The person cuts the object out of each photo, gives each full shot its angle, and may put
    close-ups on a full shot with a box. Builds an export folder straight away (for ⑥ / Brush)."""
    from src import photo_boxes as pb
    st.caption("For a few photos far apart (a turntable, a car turning in front of a fixed camera, studio "
               "shots): select the object on each photo below (box, lasso or brush), then say where each one "
               "was shot from. "
               "Alignner fits each camera to the object's outline, builds the shape from the outlines and "
               "fills the side nobody shot with the mirror.")
    photo_box_picker(paths)
    drawn = ss.get("photo_boxes") or {}
    names = [Path(x).name for x in paths]
    kinds = ss.setdefault("angle_kind", {})
    angs = ss.setdefault("angle_deg", {})
    st.markdown("**Where was each photo shot from?**")
    st.caption(ANGLE_HELP)
    from src.line_up_groups import fill_angles, line_up_groups
    groups = [g for g in (ss.get("angle_groups") or []) if set(g.paths) <= set(paths)]
    auto = ss.setdefault("angle_auto", {})
    g1_, g2_ = st.columns([1, 3])
    if g1_.button("🔗 Fill in from the line-up", key="angle_groups_go",
                  help="Lines up the photos that can be lined up, in groups. Give one photo in each group its "
                       "angle and the rest of that group get theirs from the line-up."):
        bar_ = st.progress(0.0)
        rec_ = ss.get("rec")

        def make_sfm():
            return IncrementalSfM(detector=p["detector"], max_features=p["max_features"], ratio=p["ratio"],
                                  min_inliers=p["min_inliers"], exhaustive_limit=exhaustive_limit,
                                  sequential_window=window, focal_px=focal or None,
                                  affine={"Auto": "auto", "On": True, "Off": False}[wide],
                                  per_image_lens={"Auto": "auto", "On": True, "Off": False}[mixed])
        groups = line_up_groups(paths, make_sfm, progress=lambda f, m: bar_.progress(min(1.0, f), m), first=rec_)
        ss["angle_groups"] = groups
        for x in list(auto):                       # angles filled from an earlier line-up go
            if angs.get(x) == auto[x]:
                angs.pop(x, None)
        auto.clear()
        st.rerun()
    if groups:
        grouped = {x for g in groups for x in g.paths}
        alone = [Path(x).name for x in paths if x not in grouped]
        g2_.caption("The photos line up in " + (f"{len(groups)} groups" if len(groups) > 1 else "one group") + ": "
                    + " · ".join(f"**{k + 1}** " + ", ".join(Path(x).name for x in g.paths) for k, g in enumerate(groups))
                    + ". Give one photo in each group its angle (the front, the side or the rear) and the rest "
                      "of that group are filled in. Check them below."
                    + (f" In no group, so give it its angle yourself: {', '.join(alone)}." if alone else ""))
    else:
        g2_.caption("Lining the photos up finds groups that go together (the front in one, the side and rear in "
                    "another). Then you give one photo per group its angle and Alignner fills in the rest.")
    group_of = {x: k + 1 for k, g in enumerate(groups) for x in g.paths}
    rows = []
    for x, n in zip(paths, names):
        rows.append({"Photo": n, "Selected": "✓" if x in drawn else "—",
                     "Kind": kinds.get(x, "Full shot"), "Angle (°)": angs.get(x),
                     "Angle from": (f"line-up, group {group_of[x]}" if x in auto and angs.get(x) == auto[x]
                                    else "you" if x in angs else "") if groups else ("you" if x in angs else "")})
    ed = st.data_editor(
        rows, key="angle_table", hide_index=True, **FULL,
        disabled=["Photo", "Selected", "Angle from"],
        column_config={
            "Kind": st.column_config.SelectboxColumn(options=["Full shot", "Close-up", "Leave out"], required=True,
                                                     help="Full shot: the whole object. Close-up: a part (a "
                                                          "badge, a wheel), put on a full shot below."),
            "Angle (°)": st.column_config.NumberColumn(min_value=-360, max_value=360, step=5, help=ANGLE_HELP)})
    for x, r in zip(paths, ed):
        kinds[x] = r["Kind"]
        if r["Angle (°)"] is not None and r["Angle (°)"] == r["Angle (°)"]:
            angs[x] = float(r["Angle (°)"])
        else:
            angs.pop(x, None)
    if groups:                                     # one given angle per group places the rest
        given = {x: a_ for x, a_ in angs.items() if x in set(paths) and not (x in auto and a_ == auto[x])}
        filled = fill_angles(groups, given)
        new_auto = {x: a_ for x, a_ in filled.items() if x not in given}
        if new_auto != {x: a_ for x, a_ in auto.items() if x not in given}:
            for x in auto:
                if x not in given:
                    angs.pop(x, None)
            angs.update(new_auto)
            auto.clear(); auto.update(new_auto)
            st.rerun()
    full = [x for x in paths if kinds.get(x) == "Full shot"]
    close = [x for x in paths if kinds.get(x) == "Close-up"]
    cboxes = ss.setdefault("closeup_boxes", {})
    for k_ in [k_ for k_ in cboxes if k_ not in close or cboxes[k_][0] not in full]:
        cboxes.pop(k_)
    if close and full:
        st.markdown("**Put each close-up on a full shot**")
        st.caption("Alignner finds where each close-up sits on the object by itself, gives it a camera angle of "
                   "its own (so Brush trains on it too) and adds its detail to the part it shows. Only if one "
                   "isn't found, pick the full shot that shows the same part and drag a box round that part. A "
                   "close-up that still doesn't match is left out rather than smeared on.")
        c1_, c2_ = st.columns(2)
        cp = c1_.selectbox("Close-up", close, format_func=lambda x: ("✓ " if x in cboxes else "") + Path(x).name,
                           key="cu_pick")
        prev = cboxes.get(cp, (full[0], None))[0]
        on = c2_.selectbox("Shows the same part as", full, index=full.index(prev) if prev in full else 0,
                           format_func=lambda x: Path(x).name, key=f"cu_on_{zlib.crc32(cp.encode())}")
        ci, _ = pb.shown(cp, 420)
        if ci is not None:
            c1_.image(ci, caption="Close-up", **FULL)
        img, s = pb.shown(on)
        if img is not None:
            h_, w_ = img.shape[:2]
            fig = go.Figure(go.Image(z=img))
            if cp in cboxes and cboxes[cp][0] == on and cboxes[cp][1]:
                x0, y0, x1, y1 = (v * s for v in cboxes[cp][1])
                fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="#00d0ff", width=3))
            fig.update_layout(dragmode="select", margin=dict(l=0, r=0, t=0, b=0), height=int(min(520, h_ * 0.9)),
                              xaxis=dict(visible=False), yaxis=dict(visible=False))
            ev = st.plotly_chart(fig, key=f"cu_box_{zlib.crc32((cp + on).encode())}", on_select="rerun",
                                 selection_mode=("box",), **FULL)
            bx = None
            try:
                sel_ = ev.selection if ev else None
                b_ = sel_.box[-1] if sel_ and sel_.box else None
                if b_:
                    bx = pb.from_selection(b_["x"], b_["y"], s, (round(w_ / s), round(h_ / s)), min_side=0.01)
            except (AttributeError, KeyError, IndexError, TypeError):
                bx = None
            d1_, d2_ = st.columns(2)
            if d1_.button("📌 Put it here", type="primary", disabled=bx is None, key="cu_set"):
                cboxes[cp] = (on, bx)
                st.rerun()
            if d2_.button("Take it off", disabled=cp not in cboxes, key="cu_del"):
                cboxes.pop(cp, None)
                st.rerun()
        if cboxes:
            st.caption("Placed: " + ", ".join(f"{Path(k_).name} → {Path(v_[0]).name}" for k_, v_ in cboxes.items()))
    leave = ss.setdefault("angle_leave", {})
    from src.masking import is_lasso
    if full:
        st.markdown("**Leave someone out of a full shot** (optional)")
        st.caption("A reviewer or a passer-by standing in front of the object: draw round them on that photo "
                   "(box or lasso) and press *Leave this out*. Their outline still counts as the object's shape, "
                   "but their colour is never used: that part is painted from the other photos and the mirror.")
        lp = st.selectbox("Full shot", full, format_func=lambda x: ("✓ " if leave.get(x) else "") + Path(x).name,
                          key="lo_pick")
        img, s = pb.shown(lp)
        if img is not None:
            h_, w_ = img.shape[:2]
            fw, fh = round(w_ / s), round(h_ / s)
            lo_lasso = st.radio("Draw with", ["Box", "Lasso"], horizontal=True, key="lo_draw") == "Lasso"
            fig = go.Figure(go.Image(z=img))
            for sh_ in leave.get(lp, []):
                if is_lasso(sh_):
                    fig.add_shape(type="path", path="M " + " L ".join(f"{x * s:.1f} {y * s:.1f}" for x, y in sh_) + " Z",
                                  line=dict(color="#ff4b4b", width=3), fillcolor="rgba(255,75,75,0.35)")
                else:
                    x0, y0, x1, y1 = (v * s for v in sh_)
                    fig.add_shape(type="rect", x0=x0, y0=y0, x1=x1, y1=y1, line=dict(color="#ff4b4b", width=3),
                                  fillcolor="rgba(255,75,75,0.35)")
            fig.update_layout(dragmode="lasso" if lo_lasso else "select", margin=dict(l=0, r=0, t=0, b=0),
                              height=int(min(520, h_ * 0.9)), xaxis=dict(visible=False), yaxis=dict(visible=False))
            ev = st.plotly_chart(fig, key=f"lo_box_{zlib.crc32(lp.encode())}_{int(lo_lasso)}_{len(leave.get(lp, []))}",
                                 on_select="rerun", selection_mode=("box", "lasso"), **FULL)
            shp = None
            try:
                sel_ = ev.selection if ev else None
                la = sel_.lasso[-1] if sel_ and sel_.lasso else None
                bx = sel_.box[-1] if sel_ and sel_.box else None
                if la:
                    shp = pb.lasso_from_selection(la.get("x", []), la.get("y", []), s, (fw, fh))
                elif bx:
                    shp = pb.from_selection(bx["x"], bx["y"], s, (fw, fh), min_side=0.01)
            except (AttributeError, KeyError, IndexError, TypeError):
                shp = None
            e1_, e2_ = st.columns(2)
            if e1_.button("🚫 Leave this out", type="primary", disabled=shp is None, key="lo_add"):
                leave.setdefault(lp, []).append(shp)
                st.rerun()
            if e2_.button("Use all of this photo again", disabled=not leave.get(lp), key="lo_clear"):
                leave.pop(lp, None)
                st.rerun()
    missing_cut = [Path(x).name for x in full if x not in drawn]
    missing_ang = [Path(x).name for x in full if x not in angs]
    if missing_cut:
        st.caption("Select the object on every full shot first: " + ", ".join(missing_cut))
    if missing_ang:
        st.caption("Give every full shot its angle: " + ", ".join(missing_ang))
    mirror = st.toggle("Fill the side nobody shot (mirror)", True, key="angle_mirror",
                       help="For symmetric things (cars, bottles, most products).")
    whole = st.toggle("Keep the whole photos", True, key="angle_whole",
                      help="On: the export keeps every photo whole, with a mask (masks/) that says which part "
                           "is the object, so nothing is cut out of your photos. Off: the export holds the "
                           "cut-outs. Either way the cameras are placed from the object you selected.")
    ready = len(full) >= 2 and not missing_cut and not missing_ang
    if st.button(f"🧭 Build from {len(full)} shot angle{'s' if len(full) != 1 else ''}", type="primary",
                 disabled=not ready, key="angle_go"):
        from src.shot_angles import build_from_angles, preview as angle_preview
        work = Path(ss["workdir"]) / "shot_angles"
        shutil.rmtree(work, ignore_errors=True); (work / "cuts").mkdir(parents=True)
        bar = st.progress(0.0)
        try:
            cut_paths = []
            for x in full:
                im = cv2.imread(x)
                rgba = pb.cutout(x, drawn[x], side=max(im.shape[:2]) if im is not None else 900,
                                 strokes=photo_strokes(x) or None, base=auto_mask(x), exact=brush_exact())
                if rgba is None:
                    raise ValueError(f"Nothing could be selected on {Path(x).name}. Draw round it again.")
                cp_ = work / "cuts" / (Path(x).stem + ".png")
                cv2.imwrite(str(cp_), np.dstack([rgba[..., :3][..., ::-1], rgba[..., 3]]))
                cut_paths.append(str(cp_))
            out = work / "colmap"
            sizes = [cv2.imread(c_, cv2.IMREAD_UNCHANGED).shape[:2] for c_ in cut_paths]
            left = [pb.shapes_mask(leave.get(x, []), (hw[1], hw[0])) for x, hw in zip(full, sizes)]
            b = build_from_angles(cut_paths, [angs[x] for x in full], str(out), symmetric=mirror,
                                  leave_out=left, progress=lambda f, m: bar.progress(min(1.0, f), m))
            spec = []
            if close:
                (out / "closeups").mkdir(exist_ok=True)
                for k_ in close:
                    on_, box_ = cboxes.get(k_, (None, None))
                    shape_ = drawn.get(k_)
                    im = cv2.imread(k_)
                    if im is None:
                        continue
                    if shape_ is not None or photo_strokes(k_) or auto_mask(k_) is not None:  # its own cut-out keeps only the part
                        rgba = pb.cutout(k_, shape_, side=max(im.shape[:2]), strokes=photo_strokes(k_) or None,
                                         base=auto_mask(k_), exact=brush_exact())
                        if rgba is not None:
                            im = np.dstack([rgba[..., :3][..., ::-1], rgba[..., 3]])
                    f_ = f"closeups/{Path(k_).stem}.png"
                    cv2.imwrite(str(out / f_), im)
                    spec.append({"file": f_, "on": f"{full.index(on_):02d}_{Path(on_).stem}.png" if on_ else None,
                                 "box": [float(v) for v in box_] if box_ else None})
                (out / "closeups.json").write_text(json.dumps(spec, indent=2))
                from src.closeup_place import pose_closeups
                cu_rep = pose_closeups(str(out), progress=lambda f, m: bar.progress(min(1.0, f), m))
            else:
                cu_rep = []
            if whole:
                from src.shot_angles import keep_whole_photos
                keep_whole_photos(str(out), full)
            report = {"images": len(full) + b.mirrored + sum(1 for r_ in cu_rep if r_.get("camera")), "points": b.points, "undistorted": False,
                      "shot_angles": json.loads((out / "shot_angles.json").read_text())}
            (out / "alignner_report.json").write_text(json.dumps(report, indent=2))
            ss["out_dir"] = str(out)
            ss["export_zip"] = zip_folder(out)
            ss["export_ply"] = (out / "sparse_points.ply").read_bytes()
            ss["export_info"] = report
            ss.pop("export_brush", None); ss.pop("export_dense", None)
            ss["angle_result"] = {"angles": b.angles, "heights": b.heights, "match": b.match,
                                  "names": [Path(x).name for x in full], "mirrored": b.mirrored,
                                  "closeups": len(spec), "closeup_cameras": [r_ for r_ in cu_rep],
                                  "top": angle_preview(str(out), str(work / "top.jpg"))}
        except ValueError as e:
            st.error(str(e))
    res = ss.get("angle_result")
    if res:
        st.success(f"Placed {len(res['names'])} photos"
                   + (f" + {res['mirrored']} mirrored for the side nobody shot" if res["mirrored"] else "")
                   + (f" · {res['closeups']} close-up{'s' if res['closeups'] != 1 else ''} to add" if res["closeups"] else "")
                   + ". Make the splat in ⑥: with this few photos it keeps the shape, where Brush tends to smear it.")
        if ss.get("export_zip"):
            st.download_button("⬇️ COLMAP folder for Brush (.zip)", ss["export_zip"], "alignner_shot_angles.zip",
                               "application/zip", key="angle_dl")
        st.dataframe([{"Photo": n, "Your angle": angs.get(next((x for x in paths if Path(x).name == n), ""), None),
                       "Fitted angle": round(a_ % 360), "Camera height (°)": round(e_),
                       "Outline match": f"{m_ * 100:.0f}%"}
                      for n, a_, e_, m_ in zip(res["names"], res["angles"], res["heights"], res["match"])],
                     hide_index=True, **FULL)
        if any(m_ < 0.7 for m_ in res["match"]):
            st.warning("A photo's outline matches poorly: check its angle and its cut-out.")
        elif any(m_ < 0.9 for m_ in res["match"]):
            st.info("Some outlines don't quite agree. If a cut-out still holds background (a building, the floor, "
                    "a shadow), draw it again: with this few photos that background becomes part of the car.")
        if res.get("closeup_cameras"):
            got = [r_ for r_ in res["closeup_cameras"] if r_.get("camera")]
            st.caption(f"Close-ups with a camera angle of their own: {len(got)} of {len(res['closeup_cameras'])}. "
                       + " · ".join(f"{Path(r_['file']).name}: " + ("placed" if r_.get("camera") else r_.get("note", ""))
                                    for r_ in res["closeup_cameras"]))
        if res.get("top") and Path(res["top"]).exists():
            st.image(res["top"], caption="From above: the shape, your cameras (green), mirrored ones (magenta)", width=420)


def zip_folder(folder: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted(folder.rglob("*")):
            if f.is_file():
                z.write(f, f.relative_to(folder.parent))
    return buf.getvalue()


# ─────────────────────────────────────────── Brush, run from inside Alignner
BRUSH_LENGTHS = {"Quick look · 5,000": 5_000, "Standard · 30,000": 30_000, "Long · 50,000": 50_000}
BRUSH_SLIDER_MAX = 100_000          # the slider's end; the box takes any number up to BRUSH_STEPS_MAX
BRUSH_STEPS_MAX = 1_000_000


def brush_plan():
    """(this computer, the Brush settings fitted to it or chosen by hand)."""
    hw = hw_tier.detect(ss.get("workdir") or work_dir.root())
    return hw, hw_tier.plan(hw, ss.get("fit_tier") or hw_tier.default_choice(), ss.get("fit_preset"))


def _fit_from(what: str, key: str) -> None:
    ss[what] = ss[key]


def _fit_reset(machine: str) -> None:
    hw_tier.forget(machine)
    ss.pop("fit_preset", None)


def brush_fit_control(prefix: str = "fit"):
    """Which computer-sized settings Brush uses: Auto, or a tier and preset picked by hand."""
    cfg = hw_tier.config()
    hw, fit = brush_plan()
    tiers, presets = ["auto"] + cfg["order"][::-1], list(cfg["presets"])
    ss[f"{prefix}_tier_in"] = ss.get("fit_tier") or hw_tier.default_choice()
    ss[f"{prefix}_preset_in"] = fit["preset"]
    c1, c2 = st.columns([3, 2])
    c1.selectbox("Performance", tiers, key=f"{prefix}_tier_in", on_change=_fit_from,
                 args=("fit_tier", f"{prefix}_tier_in"),
                 format_func=lambda t: "Auto (fit to this computer)" if t == "auto" else cfg["tiers"][t]["label"],
                 help="Auto looks at this computer's graphics and memory and picks settings that run smoothly. "
                      "A dedicated graphics card gets higher-quality settings by itself.")
    c2.selectbox("Preset", presets, key=f"{prefix}_preset_in", on_change=_fit_from,
                 args=("fit_preset", f"{prefix}_preset_in"), format_func=lambda p: cfg["presets"][p],
                 help="Sets the steps, photo size, view-dependent colour (SH) and the most splats allowed.")
    st.caption(hw_tier.summary(fit))
    if fit["why"]:
        st.button("Try the full settings again", key=f"{prefix}_reset", on_click=_fit_reset, args=(hw.key,))
    if fit["cpu"]:
        st.info("Brush needs graphics to train on. Make splats on the processor in ⑥ Make splats instead"
                + ("." if not fit["auto"] else ", or try Brush anyway with these light settings."))
    for w in hw_tier.warnings(hw, fit):
        st.warning(w)
    return fit


def cpu_busy() -> bool:
    """On a computer with few processor threads, heavy steps wait while Brush trains. Says so when they must."""
    if (os.cpu_count() or 8) > hw_tier.config()["safety"].get("low_threads", 4):
        return False
    from src import brush_job, video_splat
    if brush_job.running() is None and not video_splat.in_brush():
        return False
    st.warning("Brush is training. This computer has few processor threads, so wait for Brush to finish "
               "(or stop it in ⑤) before starting this.")
    return True


def work_dir_control() -> None:
    where = work_dir.root()
    kind = {True: " (SSD)", False: " (hard disk: an SSD is faster)"}.get(work_dir.is_ssd(where), "")
    st.caption(f"Working files go to {where}{kind}.")
    if DESKTOP and not os.environ.get("ALIGNNER_WORKDIR"):
        typed = st.text_input("Folder for working files", work_dir.chosen(), key="work_dir_in",
                              placeholder="Automatic",
                              help="Pick a folder on your SSD. It applies to the next photos or video you load. "
                                   "Empty: automatic.").strip().strip('"')
        if typed != work_dir.chosen():
            if work_dir.choose(typed):
                st.caption("Saved. It applies from the next load.")
            else:
                st.caption(r"Alignner can't write there. Give a full path, such as C:\AlignnerWork.")


def _steps_from(src: str) -> None:
    """Keep the steps slider and the steps box showing the same number, whichever was moved."""
    v = max(500, min(BRUSH_STEPS_MAX, int(ss.get(src) or 30_000)))
    ss["brush_steps"] = ss["brush_steps_in"] = v
    ss["brush_steps_slide"] = min(BRUSH_SLIDER_MAX, max(500, int(round(v / 500.0)) * 500))


def _steps_pick(v: int) -> None:
    ss["brush_steps_in"] = v
    _steps_from("brush_steps_in")


@st.cache_data(ttl=10, show_spinner=False)
def _card_now():
    """The graphics card's temperature and memory, read at most every 10 seconds."""
    return pc_guard.read_card(timeout=2.0)


def _rerun_part() -> None:
    """Refresh just the part of the page that was pressed, where Streamlit can."""
    try:
        st.rerun(scope="fragment")
    except (TypeError, st.errors.StreamlitAPIException):
        st.rerun()


def brush_steps_control(fit: Optional[dict] = None) -> int:
    """How many steps Brush trains for: a slider to drag, a box to type any number into, and three
    quick picks. All three always show and always agree."""
    if "brush_steps" not in ss:
        _steps_pick(fit["steps"] if fit else 30_000)
    lengths = BRUSH_LENGTHS
    if fit and not fit["classic_steps"]:
        lengths = {f"{p['preset_label']} · {p['steps']:,}": p["steps"] for p in
                   (hw_tier.settings(fit["tier"], n, fit["ram_gb"], fit["threads"]) for n in hw_tier.config()["presets"])}
    st.markdown("How many steps to train", help="More steps give sharper splats and take longer. Brush shows "
                "the time left while it runs. Brush's own default is 30,000; past about 50,000 the gain is small. "
                "When a run ends you can also carry on training it for more steps.")
    picks = st.columns(len(lengths))
    for col, (label, v) in zip(picks, lengths.items()):
        col.button(label, key=f"brush_pick_{v}", on_click=_steps_pick, args=(v,),
                   type="primary" if ss["brush_steps"] == v else "secondary", **FULL)
    # a widget that wasn't on the page in some run loses its number; put the agreed one back first
    if ss.get("brush_steps_in") != ss["brush_steps"]:
        ss["brush_steps_in"] = ss["brush_steps"]
    if "brush_steps_slide" not in ss:
        ss["brush_steps_slide"] = min(BRUSH_SLIDER_MAX, max(500, int(round(ss["brush_steps"] / 500.0)) * 500))
    c1, c2 = st.columns([3, 1], vertical_alignment="bottom") if _ver >= (1, 36) else st.columns([3, 1])
    c1.slider("Drag to set the steps", 500, BRUSH_SLIDER_MAX, step=500, key="brush_steps_slide",
              on_change=_steps_from, args=("brush_steps_slide",), format="%d steps",
              label_visibility="collapsed")
    c2.number_input("Steps", 500, BRUSH_STEPS_MAX, step=500, key="brush_steps_in",
                    on_change=_steps_from, args=("brush_steps_in",), label_visibility="collapsed",
                    help="Type any number from 500 to 1,000,000.")
    return int(ss["brush_steps"])


def brush_settings(out_dir: Optional[Path] = None) -> dict:
    """The Brush studio, laid out like the Brush app: the splat (Scene) and Stats on the left, drawn live
    while Brush trains, and Settings on the right. Brush is found on its own where it can be."""
    from src import brush_run
    if "brush_exe" not in ss:
        ss["brush_exe"] = brush_run.find_brush()
    exe = ss.get("brush_exe")
    info = ss.get("brush_info")
    if exe and (not info or info.exe != exe):
        try:
            info = ss["brush_info"] = brush_run.inspect(exe)
        except brush_run.BrushError as e:
            st.warning(str(e))
            exe = ss["brush_exe"] = None
    st.markdown("#### 🖌️ Brush studio")
    if (out_dir is not None and not ss.get("by_angle") and not (ss.get("object_masks") and ss.get("object_use"))
            and not (Path(out_dir) / "masks").is_dir()):
        st.caption("Brush trains the background too. Thin spikes grow where only one or two photos see a spot, "
                   "and that is mostly the background. For a clean object, mark it in *🎯 Mask the main object* "
                   "first: Brush then keeps the background clear and puts every splat on the object. "
                   "*Start from Alignner's own splats* also gives Brush a start with no spikes.")
    scene_col, set_col = st.columns([3, 2], gap="medium")
    with scene_col:
        from src import splat_live
        static_on = bool(st.get_option("server.enableStaticServing"))
        job_ = _watched_job()
        lid = job_.live_id if job_ is not None else _live_id()
        fit_sh = brush_plan()[1]["sh_degree"]
        try:
            sh_ = int(float((ss.get("brush_all") and ss.get(f"brush_opt_--sh-degree_{fit_sh}")) or fit_sh))
        except ValueError:
            sh_ = fit_sh
        sp_ = {"base": splat_live.url(lid, "") if static_on else "", "cams": _studio_cameras(out_dir),
               "height": 480, "sh": sh_, "start": 0}
        res_ = ss.get("brush_out")
        if not static_on and res_ and Path(res_["ply"]).exists():
            # no static serving: the finished splat comes with the page (no live view while training)
            if ss.get("studio_inline_for") != res_["ply"]:
                import base64
                b_ = splat_live.to_splat(res_["ply"])
                ss["studio_inline"] = {"data": base64.b64encode(b_["bytes"]).decode(),
                                       "status": {"state": "done", "iter": res_["steps"], "steps": res_["steps"],
                                                  "seconds": res_["seconds"], "splats": res_["splats"],
                                                  "shown": b_["shown"], "total": b_["total"], "centre": b_["centre"]}}
                ss["studio_inline_for"] = res_["ply"]
            sp_["inline"] = ss["studio_inline"]
        splat_studio(key="studio", **sp_)
    set_col.markdown("**Settings**")
    with set_col.expander(f"Brush · {info.version} found" if exe and info else "Brush · not found yet",
                          expanded=not exe):
        if exe and info:
            st.caption(f"Using `{exe}`. Brush trains on this computer's graphics, the same as when you open "
                       "the folder in Brush yourself.")
        else:
            st.markdown("Brush is free and open source. Alignner can get the official release for you, "
                        f"or you can point to the `brush_app` you already have. [Brush's page]({brush_run.RELEASES})")
            if st.button("⬇️ Get Brush", key="brush_get"):
                bar = st.progress(0.0, "Downloading Brush…")
                try:
                    ss["brush_exe"] = brush_run.download_brush(progress=lambda f, m: bar.progress(min(1.0, f), m))
                    ss.pop("brush_info", None)
                    st.rerun()
                except brush_run.BrushError as e:
                    st.error(str(e))
        typed = st.text_input("Where brush_app is (optional)", "", key="brush_path_in",
                              placeholder=r"C:\Users\you\Downloads\brush-app-x86_64-pc-windows-msvc\brush_app.exe")
        if typed.strip() and typed.strip().strip('"') != exe:
            p_ = typed.strip().strip('"')
            try:
                ss["brush_info"] = brush_run.inspect(p_)
                ss["brush_exe"] = exe = p_
                brush_run.remember(p_)
                st.success("Brush found. Alignner will remember it.")
            except brush_run.BrushError as e:
                st.error(str(e))
    with set_col:
        fit = brush_fit_control()
        sizes = sorted({800, 960, 1024, 1200, 1280, 1600, 1920, 2560, 3840, fit["max_resolution"]})
        # a new tier or preset resets the steps and size; changes by hand stay until then
        sig = (fit["tier"], fit["preset"], fit["steps"], fit["max_resolution"])
        if ss.get("fit_sig") != sig:
            ss["fit_sig"] = sig
            _steps_pick(fit["steps"])
            ss["fit_res"] = fit["max_resolution"]
        steps = brush_steps_control(fit)
        ss["brush_res"] = ss.get("fit_res") if ss.get("fit_res") in sizes else fit["max_resolution"]
        res = st.select_slider("Photo size Brush trains on", sizes, key="brush_res",
                               on_change=_fit_from, args=("fit_res", "brush_res"),
                               format_func=lambda v: f"up to {v}px",
                               help="Brush shrinks larger photos to this width. Larger keeps more detail and "
                                    "needs more graphics memory.")
        grow = st.toggle("Small photos first, then larger", True, key="brush_grow",
                         help="Brush learns the shape and colours on small photos, which is much quicker, then adds the "
                              "fine detail at full size. Same number of steps, less time. Turn it off to train at "
                              "full size from the first step. It isn't used with Brush's own window open.")
        hot = st.select_slider("Pause when the graphics card gets hotter than", [75, 80, 85, 90, 0], pc_guard.HOT,
                               key="brush_hot", format_func=lambda v: f"{v} °C" if v else "never",
                               help="Above this Brush stands still until the card is 10 °C cooler, then carries on by "
                                    "itself. Needs an NVIDIA card. Laptops often run warm: 80 is gentler and slower.")
        with st.expander("How your PC is looked after"):
            for line in pc_guard.about(_card_now(), hot or None, fit):
                st.caption(line)
            work_dir_control()
        hold = st.toggle("Score on unseen photos", False, key="brush_hold",
                         help="Keeps every 8th photo out of training and checks the splat against it at the end "
                              "(the same photos ⑥ uses). With few photos, leave this off so Brush sees every side.")
        clean = st.toggle("Clean the splat afterwards", True, key="brush_clean",
                          help="Runs ⑦ on the result: needles trimmed, halos shrunk, haze and floaters removed. "
                               "The view above trims the spikes while Brush trains too, so you watch what you'll get. "
                               "The untouched splat is kept too.")
        own = st.toggle("Start from Alignner's own splats", True, key="brush_own",
                        help="When ⑥ has made splats for this export, Brush starts from them instead of loose points. "
                             "The car keeps its shape and colour, and Brush sharpens it, which matters most with "
                             "few photos. Make them in ⑥ first.")
        can_view = bool(info and info.viewer)
        viewer = st.toggle("Also open Brush's own window while it trains", False, key="brush_viewer",
                           disabled=not can_view,
                           help="The studio here already shows the splat forming. This also opens Brush's own window "
                                "next to Alignner, with its own controls. It stays open when training ends; close it "
                                "when you're done. Drawing in two places takes a little graphics time from training."
                                + ("" if can_view else " This Brush version can't show its window from Alignner."))
        extra = []
        if info and st.toggle("Set every Brush setting myself", False, key="brush_all",
                              help="All of Brush's own training settings, read from the Brush you have. Leave a box "
                                   "as it is to keep Brush's default or the value fitted to this computer."):
            from src import brush_run
            opts_ = brush_run.options(info)
            fitted = hw_tier.brush_args(fit, steps, info.flags, card_cap=pc_guard.splat_ceiling(_card_now()))
            fitted = dict(zip(fitted[::2], fitted[1::2]))
            vals = {}
            for grp in dict.fromkeys(o.group for o in opts_):
                st.markdown(f"**{grp}**")
                cols = st.columns(2)
                for k_, o in enumerate([o for o in opts_ if o.group == grp]):
                    name = o.flag[2:].replace("-", " ").capitalize()
                    base = fitted.get(o.flag, o.default or "")
                    key_ = f"brush_opt_{o.flag}" + (f"_{base}" if o.flag in fitted else "")
                    v = cols[k_ % 2].text_input(name, base, key=key_, help=o.help or None,
                                                placeholder="not set" if o.default is None else None)
                    if v.strip() and v.strip() != base:
                        try:
                            float(v)
                            vals[o.flag] = v.strip()
                        except ValueError:
                            cols[k_ % 2].caption(f"{name} needs a number; Brush's default is used.")
            extra = brush_run.changed_args(opts_, {f: v for f, v in vals.items() if f not in fitted})
            extra += [x for f, v in vals.items() if f in fitted for x in (f, v)]
            if extra:
                st.caption("Passed to Brush: `" + " ".join(extra) + "`")
    return {"exe": ss.get("brush_exe"), "steps": steps, "max_resolution": res,
            "hold_out": hold, "clean": clean, "own": own, "viewer": viewer, "extra": extra,
            "grow": grow, "hot": hot or None, "plan": fit}


def build_in_brush(out_dir: Path, opts: dict) -> bool:
    """Start Brush on the prepared export. It trains on its own, away from the page, so pressing
    things here doesn't stop it; brush_job_panel follows it and brings the splat back.
    opts["before"]: carry on training that earlier result instead of starting over."""
    from src import brush_job, brush_run
    try:
        brush_job.start(_live_id(), str(out_dir), str(out_dir.parent / "brush_run"), opts)
    except brush_run.BrushError as e:
        st.error(str(e))
        return False
    ss.pop("brush_out", None)
    ss.pop("brush_spin", None)
    return True


def _watched_job():
    from src import brush_job
    return brush_job.get(_live_id()) or (brush_job.running() if DESKTOP else None)


@st.fragment(run_every=2)
def brush_job_panel() -> None:
    """Where Brush stands, refreshed every 2 seconds on its own. Only the Stop button ends training."""
    from src import brush_job
    job = _watched_job()
    if job is None:
        return
    if job.running:
        c1, c2, c3 = st.columns([4, 1, 1])
        c1.progress(job.fraction, job.message)
        if c3.button("▶️ Go on" if job.paused else "⏸ Pause", key="brush_pause",
                     help="Pause lets your graphics card rest. Nothing is lost: Brush stands still where it is."):
            job.pause(not job.paused)
            _rerun_part()
        if c2.button("⏹ Stop Brush", key="brush_stop", help="Ends training. The last saved splat is kept."):
            job.stop()
        st.caption(("Brush's window shows it too. " if job.opts.get("viewer") else "")
                   + "Brush keeps training while you use the rest of Alignner; only Stop ends it."
                   + (" Heavy steps such as aligning wait until it is done."
                      if (job.opts.get("plan") or {}).get("one_job_at_a_time") else ""))
        return
    # finished: bring the result to this page once, then the whole page shows it
    if job.result is not None:
        ss["brush_out"] = job.result
        ss.pop("brush_spin", None)
    elif job.error:
        ss["brush_error"] = job.error
    brush_job.forget(job.live_id)
    st.rerun()


def carry_on_panel(res: dict, opts: Optional[dict], out_dir: Optional[Path]) -> None:
    """Train the splat Brush just made for more steps, from where it stopped, instead of starting over."""
    from src import brush_job as _bj
    busy = _bj.running() is not None
    ready = bool(opts and opts.get("exe") and out_dir is not None and out_dir.exists() and "export_zip" in ss
                 and Path(res.get("raw") or "").exists())
    st.markdown("**Not sharp enough yet? Carry on training it**",
                help="Brush picks the splat up at the step it reached and trains it further, with the same photos. "
                     "Nothing starts over. The settings above are used again (photo size, scoring, cleaning). "
                     "The splat you have now is kept, so you can compare the two and keep either.")
    if "brush_more" not in ss:
        ss["brush_more"] = 5_000
    c1, c2 = st.columns([2, 1], vertical_alignment="bottom") if _ver >= (1, 36) else st.columns([2, 1])
    more = int(c1.number_input("More steps", 500, BRUSH_STEPS_MAX, step=500, key="brush_more",
                               help="How many steps to add to the ones already done."))
    done = int(res["steps"])
    go = c2.button(f"▶️ Continue to {done + more:,} steps", key="brush_continue", type="primary",
                   disabled=busy or not ready, **FULL)
    if not ready and not busy:
        st.caption("Prepare the export again to carry on (it was changed or removed since this splat was made).")
    if go:
        o = dict(opts, steps=done + more, before={k: res.get(k) for k in
                                                  ("steps", "raw", "psnr", "splats", "pictures", "seconds",
                                                   "seconds_total")})
        if build_in_brush(out_dir, o):
            st.rerun()


def show_brush_result(opts: Optional[dict] = None, out_dir: Optional[Path] = None) -> None:
    res = ss.get("brush_out")
    if not res or not Path(res["ply"]).exists():
        return
    secs = res.get("seconds_total") or res["seconds"]
    mins = secs / 60
    score = f" · unseen photos PSNR {res['psnr']:.2f}, SSIM {res['ssim']:.3f}" if res.get("psnr") else ""
    if res.get("stopped_at"):
        st.warning(f"Stopped at step {res['stopped_at']:,} of {res.get('planned', res['steps']):,}. "
                   f"This is Brush's last save: {res['splats']:,} splats{score}. You can carry on from here below.")
    else:
        st.success(f"Brush made {res['splats']:,} splats in {res['steps']:,} steps ({mins:.0f} min)" + score)
    if res.get("note"):
        st.info(res["note"])
    b4 = res.get("before")
    if b4:
        was = f"PSNR {b4['psnr']:.2f} → {res['psnr']:.2f}" if b4.get("psnr") and res.get("psnr") else ""
        st.caption(f"Carried on from step {b4['steps']:,} to {res['steps']:,}. " + (was + ". " if was else "")
                   + "The earlier splat is kept below.")
    if res.get("clean"):
        st.caption(f"Cleaned: {res['clean']}")
    if res["pictures"]:
        st.caption("Your photo │ the splat Brush made, seen from the same camera"
                   + (" (photos Brush never trained on)" if res.get("psnr") else ""))
        old_pics = dict((n, p_) for p_, n in (b4 or {}).get("pictures") or [] if Path(p_).exists())
        for pic, name in res["pictures"]:
            if name in old_pics:
                cc_ = st.columns(2)
                cc_[0].image(old_pics[name], caption=f"{name} · step {b4['steps']:,}", **FULL)
                cc_[1].image(pic, caption=f"{name} · step {res['steps']:,}", **FULL)
            else:
                st.image(pic, caption=name, **FULL)
    carry_on_panel(res, opts, out_dir)
    rec_ = ss.get("rec")
    if rec_ is not None:
        if st.button("🔄 Spin it round", key="brush_spin_btn"):
            from src.quick_preview import turntable, object_splats, viewer_html
            from src.splat_eval import load_splats
            import base64
            bar = st.progress(0.0, "Turning the splat…")
            jpgs = turntable(object_splats(load_splats(res["ply"]), rec_), rec_, frames=36, width=480,
                             progress=lambda f, m: bar.progress(min(1.0, max(0.0, (f - 0.7) / 0.3)), m))
            bar.empty()
            ss["brush_spin"] = viewer_html([base64.b64encode(j).decode() for j in jpgs], embedded=True)
        if ss.get("brush_spin"):
            import streamlit.components.v1 as components
            components.html(ss["brush_spin"], height=420)
    data = Path(res["ply"]).read_bytes()
    cc = st.columns(3)
    cc[0].download_button("⬇️ Brush splat (.ply)", data, "brush_splat.ply", type="primary")
    if res.get("clean") and Path(res["raw"]).exists():
        cc[1].download_button("⬇️ Untouched splat (.ply)", Path(res["raw"]).read_bytes(), "brush_splat_raw.ply")
    if b4 and Path(b4["raw"]).exists():
        st.download_button(f"⬇️ The earlier splat, step {b4['steps']:,} (.ply)", Path(b4["raw"]).read_bytes(),
                           f"brush_splat_step{b4['steps']}.ply", key="brush_before_dl")
    if DESKTOP:
        if cc[2].button("📂 Save to folder & open it", key="save_brush"):
            dst = save_folder("brush_splat")
            (dst / "brush_splat.ply").write_bytes(data)
            ss["saved_brush"] = str(dst)
            open_folder(dst)
        if ss.get("brush_exe") and st.button("👀 Look at it in Brush", key="brush_view"):
            try:
                subprocess.Popen([ss["brush_exe"], res["ply"], "--with-viewer"],
                                 **({"creationflags": 0x00000008} if os.name == "nt" else {"start_new_session": True}))
            except OSError as e:
                st.error(f"Brush didn't open ({e}).")
        if ss.get("saved_brush"):
            st.info(f"Saved to {ss['saved_brush']} — opens in Fumoca, SuperSplat or Brush.")


def err_color(e):
    if e is None:
        return "#ff5a5a"
    t = min(1.0, max(0.0, (e - 0.3) / 1.7))          # 0.3px green → 2px red
    r, g = int(80 + 175 * t), int(255 - 150 * t)
    return f"rgb({r},{g},60)"


def _rec_key(rec):
    """Changes whenever the model does: a new line-up (a new object) or a scene edit (each one is logged)."""
    return id(rec), len(ss.get("scene_log", []))


def rec_quality(rec):
    """T.image_quality, worked out once per version of the model. It walks every point and
    every photo: with 714 photos about 2 s, and every click ran it four times."""
    hit = ss.get("_quality_cache")
    if not hit or hit[0] != _rec_key(rec):
        hit = (_rec_key(rec), T.image_quality(rec))
        ss["_quality_cache"] = hit
    return hit[1]


def scene_figure(rec, show_cams=True, show_pts=True, max_pts=60000, pt_size=1.6, dense=None):
    """The 3D view, made once per version of the model and choice of options (building it with
    60,000 points took about a second, twice on every click)."""
    key = (_rec_key(rec), show_cams, show_pts, max_pts, pt_size, id(dense))
    figs = ss.setdefault("_figure_cache", {})
    if key not in figs:
        for k_ in [k_ for k_ in figs if k_[0] != key[0]]:
            figs.pop(k_)                                  # an older model: drop its views
        figs[key] = _scene_figure(rec, show_cams, show_pts, max_pts, pt_size, dense)
    return figs[key]


def _scene_figure(rec, show_cams=True, show_pts=True, max_pts=60000, pt_size=1.6, dense=None):
    fig = go.Figure()
    reg = rec.registered_views
    if show_pts and dense is not None and len(dense):
        ix = np.random.default_rng(0).choice(len(dense), min(max_pts, len(dense)), replace=False)
        P = dense.points[ix].astype(np.float64); C = dense.colors[ix]
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", name="Dense cloud",
                                   marker=dict(size=pt_size, color=[f"rgb({r},{g},{b})" for r, g, b in C]), hoverinfo="skip"))
    elif show_pts and rec.points:
        pts = rec.points
        ix = np.random.default_rng(0).choice(len(pts), min(max_pts, len(pts)), replace=False)
        P = np.array([pts[i].xyz for i in ix]); C = np.array([pts[i].color for i in ix])
        # Keep far strays from zooming the view out (display only; ④ Scene removes them for real)
        lo, hi = np.percentile(P, 1, axis=0), np.percentile(P, 99, axis=0)
        pad = (hi - lo) * 0.25
        keep = np.all((P >= lo - pad) & (P <= hi + pad), axis=1)
        P, C = P[keep], C[keep]
        fig.add_trace(go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers", name="Sparse points",
                                   marker=dict(size=pt_size, color=[f"rgb({r},{g},{b})" for r, g, b in C]),
                                   hoverinfo="skip"))
    if show_cams and reg:
        q = {x.view_id: x for x in rec_quality(rec)}
        centers = np.array([camera_center(v) for v in reg])
        spread = np.median(np.linalg.norm(centers - centers.mean(0), axis=1)) if len(reg) > 1 else 1.0
        d = max(1e-3, 0.12 * spread)
        xs, ys, zs = [], [], []
        for v in reg:
            cam = rec.cameras[v.camera_id]
            Rc, _ = cv2.Rodrigues(v.rvec)
            C = camera_center(v)
            hw, hh = cam.width / (2 * cam.f) * d, cam.height / (2 * cam.f) * d
            corners = [Rc.T @ (np.array(c) - v.tvec) for c in ([-hw, -hh, d], [hw, -hh, d], [hw, hh, d], [-hw, hh, d])]
            for a, b in [(C, corners[0]), (C, corners[1]), (C, corners[2]), (C, corners[3]),
                         (corners[0], corners[1]), (corners[1], corners[2]), (corners[2], corners[3]), (corners[3], corners[0])]:
                xs += [a[0], b[0], None]; ys += [a[1], b[1], None]; zs += [a[2], b[2], None]
        fig.add_trace(go.Scatter3d(x=xs, y=ys, z=zs, mode="lines", name="Cameras", line=dict(color=ACCENT, width=2), hoverinfo="skip"))
        fig.add_trace(go.Scatter3d(
            x=centers[:, 0], y=centers[:, 1], z=centers[:, 2], mode="markers", name="Camera centres",
            marker=dict(size=4, color=[err_color(q[v.id].mean_error_px) for v in reg]),
            text=[f"{q[v.id].name}<br>{q[v.id].observations} pts · {q[v.id].mean_error_px or 0:.2f}px" for v in reg],
            hoverinfo="text"))
    fig.update_layout(template="plotly_dark", paper_bgcolor="#0b0d10", plot_bgcolor="#0b0d10", height=720,
                      margin=dict(l=0, r=0, b=0, t=10), legend=dict(orientation="h", y=1.02, x=0),
                      scene=dict(aspectmode="data", bgcolor="#0b0d10",
                                 xaxis=dict(visible=False), yaxis=dict(visible=False), zaxis=dict(visible=False)))
    return fig


def set_rec(rec, out_dir):
    ss["rec"] = rec
    ss["rec_aligned"] = copy.deepcopy(rec)          # for "Reset scene edits"
    ss["out_dir"] = out_dir
    ss["scene_log"] = []
    ss.pop("export_zip", None)



@st.fragment(run_every=1)
def align_job_panel() -> None:
    """Progress of the alignment running in its own process, refreshed every second. Stop ends it."""
    job = ss.get("align_job")
    if job is None:
        return
    if job.running():
        c1, c2 = st.columns([5, 1])
        f, m = job.progress()
        c1.progress(min(1.0, max(0.0, f)), m)
        if c2.button("⏹ Stop", key="align_stop", help="Ends the alignment. Nothing half-done is kept."):
            job.stop()
            ss.pop("align_job", None)
            ss["align_msg"] = ("warning", "Alignment stopped. Nothing from this run was kept.")
            st.rerun()
        return
    out = job.outcome()
    ss.pop("align_job", None)
    if out["state"] == "done":
        if "object_first" in out.get("info", {}):
            ss["object_first"] = out["info"]["object_first"]
        set_rec(out["rec"], str(Path(ss["workdir"]) / "colmap"))
    elif out["state"] == "failed":
        ss["align_msg"] = ("error", out.get("error", "Alignment failed."))
    st.rerun()


# ─────────────────────────────────────────── tabs
t_live, t_in, t_align, t_inspect, t_scene, t_export, t_splat, t_clean = st.tabs(
    ["⓪ Live capture", "① Inputs", "② Align", "③ Inspect", "④ Scene", "⑤ Export", "⑥ Make splats", "⑦ Clean splats"])


def _dome_figure(stt):
    fig = go.Figure()
    under = len(stt["dome"]) > 3                    # outer blue ring: underneath, looking up at the base
    radii = [(0.62, 1.0), (0.3, 0.6), (0.0, 0.28), (1.04, 1.24)]
    top = 1.24 if under else 1.0
    for (r0, r1), band in zip(radii, stt["dome"]):
        n = len(band["sectors"])
        on, half, off = ("#4fb3ff", "#2f6fa8", "#1d2a3a") if band.get("under") else ("#c8ff00", "#7a9a00", "#2a2f37")
        fig.add_trace(go.Barpolar(
            r=[(r1 - r0) / top] * n, base=[r0 / top] * n, theta=[(k + 0.5) * 360 / n for k in range(n)],
            width=[360 / n - 2] * n,
            marker_color=["#121418" if not a else on if c >= 2 else half if c == 1 else off
                          for c, a in zip(band["sectors"], band.get("active") or [True] * n)],
            hovertext=[("underneath" if band.get("under") else f"{band['lo']:.0f}–{band['hi']:.0f}° up")
                       + f" · {c} photo(s)" for c in band["sectors"]],
            hoverinfo="text", showlegend=False))
    if stt.get("last"):
        el = stt["last"]["el"]
        r = 1.14 if (under and el < -10) else 0.81 if el < 25 else 0.45 if el < 55 else 0.14
        fig.add_trace(go.Scatterpolar(r=[r / top], theta=[stt["last"]["az"]],
                                      mode="markers", marker=dict(size=13, color="white", line=dict(color="#111", width=2)),
                                      hoverinfo="skip", showlegend=False))
    fig.update_layout(polar=dict(bgcolor="rgba(0,0,0,0)", radialaxis=dict(visible=False, range=[0, 1]),
                                 angularaxis=dict(visible=False, rotation=90, direction="clockwise")),
                      paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=10, r=10, t=10, b=10), height=330)
    return fig


with t_live:
    from src.licensing import activate_license, license_status
    live_license = license_status("live_capture")
    if live_license["licensed"]:
        st.success(f"Live capture licensed to {live_license['customer']}.")
    elif live_license["required"]:
        st.warning(f"A valid live-capture licence is required: {live_license['reason']}")
    else:
        st.caption("Local capture is enabled. Commercial deployments can enforce signed, offline customer licences.")
    if live_license["configured"] or live_license["required"]:
        licence_upload = st.file_uploader("Activate live-capture licence (.json)", type=["json"], key="live_license_upload")
        if licence_upload is not None:
            try:
                activated = activate_license(licence_upload.getvalue())
                st.success(f"Licence activated for {activated['customer']}.")
                st.rerun()
            except Exception as exc:
                st.error(f"Licence activation failed: {exc}")
    st.markdown('<div class="an-step">Shoot with your phone and watch coverage fill in. Every photo is checked as it '
                'arrives (sharp? overlapping?), the set is re-aligned in the background, and the dome shows which '
                'angles are still missing. Phone and laptop must be on the same Wi-Fi.</div>', unsafe_allow_html=True)
    srv = ss.get("live_server")
    if ss.get("live_msg"):
        st.success(ss["live_msg"])
    if srv is None:
        c1, c2 = st.columns([1, 2])
        goal = c1.radio("What are you capturing?", ["All the way round (360°)", "Half round (180°)",
                                                    "Front only (~90°, e.g. a TV on a wall)"],
                        help="The score and guidance only judge the angles you mean to cover. Can be changed "
                             "on the phone too.")
        has_inside = c1.toggle("Object has an inside to capture", False,
                               help="Bags, caps, cups, boxes, car interiors: adds an Inside pass to the score.")
        has_under = c1.toggle("Object has an underside to capture", False,
                              help="Shoes, products, anything whose base should show: adds an Underneath ring to "
                                   "the dome and the score. Prop the object up (a glass or a stand) rather than "
                                   "turning it over, so the background still matches.")
        reach = c1.radio("Phone connects over", ["Same Wi-Fi", "Anywhere (mobile data)"], horizontal=True,
                         help="Anywhere: the phone reaches this computer over the internet through a free, "
                              "temporary Cloudflare link (no account). Photos go straight to this computer; "
                              "they are not stored in the cloud. Uses the phone's data.")
        if c1.button("📱 Start live capture", type="primary", disabled=not live_license["allowed"]):
            from src.live import LiveCapture
            from src.capture_server import CaptureServer
            tmp = Path(work_dir.make(prefix="alignner_live_"))
            sess = LiveCapture(str(tmp / "input"), has_inside=has_inside, has_under=has_under,
                               span={"All": 360, "Hal": 180, "Fro": 90}[goal[:3]])
            anywhere = reach.startswith("Anywhere")
            host = "127.0.0.1" if anywhere else "0.0.0.0"     # anywhere: only the tunnel can reach it
            try:
                srv = CaptureServer(sess, port=8765, host=host)
            except OSError:
                srv = CaptureServer(sess, port=0, host=host)
            srv.start()
            if anywhere:
                bar = st.progress(0.0, "Opening the internet link…")
                try:
                    srv.open_to_internet(progress=lambda f, m: bar.progress(min(1.0, f), m))
                except Exception as e:
                    srv.stop()
                    st.error(f"Couldn't open the internet link ({e}). Use *Same Wi-Fi* or the phone's hotspot.")
                    st.stop()
            ss["live_server"] = srv; ss["live_dir"] = str(tmp); ss.pop("live_msg", None)
            st.rerun()
        c2.caption("Tip: walk round the object in small steps (about 15° each), keep it centred, then do a "
                   "lower and a higher ring. Use Close-up for dark or plain parts, Inside for openings and "
                   "Underneath for the base.")
    else:
        sess = srv.session
        c1, c2 = st.columns([1, 2])
        with c1:
            import streamlit.components.v1 as components
            components.html(f"""
              <div id="q" style="background:#fff;padding:10px;border-radius:10px;width:220px"></div>
              <script src="https://cdnjs.cloudflare.com/ajax/libs/qrcodejs/1.0.0/qrcode.min.js"></script>
              <script>new QRCode(document.getElementById('q'),{{text:{json.dumps(srv.app_url)},width:200,height:200}});</script>""",
                            height=250)
        with c2:
            st.markdown("**Scan with your phone camera.** It opens the *Alignner Capture* app already connected to "
                        "this session. Add it to the phone's Home Screen once: after that it works with no signal "
                        "(photos wait on the phone and arrive here when it's back).")
            with st.expander("Other ways to connect"):
                st.caption("App link (same as the QR code):")
                st.code(srv.app_url, language=None)
                st.caption("Plain browser page on this computer (no install, needs a connection the whole time):")
                st.code(srv.url, language=None)
            if srv.tunnel is not None:
                st.caption("🌍 **Anywhere link:** works over mobile data from any location, with a normal secure "
                           "connection (no warning). It changes every session and stops when you end it.")
            st.caption("**First time only (Wi-Fi link):** the phone warns that the connection isn't private (Alignner makes its own "
                       "certificate, because phones only allow the camera over HTTPS). Tap *Advanced → Proceed*. "
                       "Then hold the phone up and move slowly round the object: with *Auto shoot* on, a photo is "
                       "taken each time you've moved to a new angle and the phone is steady; tap the shutter any time.")
            st.caption("If nothing loads: check both are on the same Wi-Fi, and allow Python on *private networks* "
                       "if Windows asks. Only someone with this link can send photos; it stops when you end the session.")

        def live_panel():
            stt = sess.status(points=15000)
            m = st.columns(4)
            m[0].metric("Capture score", f"{stt['score']}/100", stt["grade"], delta_color="off")
            m[1].metric("Photos", stt["photos"])
            m[2].metric("Placed", stt["placed"])
            m[3].metric("Re-align", "updating…" if stt["solving"] else f"{stt['solve_seconds']} s")
            st.info("**Next:** " + stt["next"])
            d1, d2 = st.columns([1, 1.4])
            with d1:
                st.plotly_chart(_dome_figure(stt), key="live_dome", **FULL)
                st.caption("Seen from above: outer ring low, centre top, blue outer ring underneath (if asked for). "
                           "Bright = 2+ sharp photos, white dot = last photo.")
                st.dataframe([{"Part": k.capitalize(), "Done": f"{v['value']:.0%}", "Weight": v["weight"]}
                              for k, v in stt["parts"].items()], hide_index=True, **FULL)
            with d2:
                if stt.get("points"):
                    P = np.array(stt["points"]); C = np.array(stt["colors"]); cams = np.array(stt["cameras"])
                    fig = go.Figure([go.Scatter3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], mode="markers",
                                                  marker=dict(size=1.6, color=[f"rgb({r},{g},{b})" for r, g, b in C]),
                                                  hoverinfo="skip", name="points"),
                                     go.Scatter3d(x=cams[:, 0], y=cams[:, 1], z=cams[:, 2], mode="markers",
                                                  marker=dict(size=4, color=ACCENT), name="photos")])
                    fig.update_layout(scene=dict(aspectmode="data", xaxis_visible=False, yaxis_visible=False,
                                                 zaxis_visible=False, bgcolor="#0d0f12"),
                                      paper_bgcolor="rgba(0,0,0,0)", margin=dict(l=0, r=0, t=0, b=0), height=420,
                                      showlegend=False, uirevision="live")
                    st.plotly_chart(fig, key="live_pts", **FULL)
                elif stt.get("error") and stt["photos"] >= 3:
                    st.caption("Not enough overlap yet to place the photos — keep shooting in small steps.")
            bad = [s_ for s_ in stt["shots"] if s_["issues"] or (stt["solves"] and not s_["placed"])]
            if bad:
                st.caption("Photos to retake: " + ", ".join(
                    f"#{s_['i'] + 1} ({s_['issues'][0] if s_['issues'] else 'not placed'})" for s_ in bad[-8:]))

        frag = getattr(st, "fragment", None)
        if frag is not None:
            frag(run_every=3)(live_panel)()
        else:
            live_panel(); st.button("Refresh")
        st.markdown("#### ✨ Quick client preview")
        st.caption("A fast spin-around preview made from the photos so far (a few minutes on the CPU) to show "
                   "the client on the spot. The phone app has the same button. The full-quality model is made "
                   "afterwards with ② Align → Export → Brush or ⑥ Make splats.")
        if st.button("Make quick preview", disabled=sess.rec is None, key="pv_go"):
            sess.start_preview()

        def preview_panel():
            ps = sess.preview_status()
            if ps["state"] == "running":
                st.progress(min(1.0, ps["progress"] or 0.0), ps["msg"] or "Working…")
            elif ps["state"] == "error":
                st.error(ps["msg"])
            elif ps["state"] == "done":
                frames = sess.preview.get("frames") or []
                k = st.slider("Spin", 0, max(0, len(frames) - 1), 0, key="pv_k")
                st.image(frames[k], caption=f"Quick preview · made in {ps['seconds']} s", **FULL)
                info = sess.preview.get("info") or {}
                d1, d2 = st.columns(2)
                if info.get("html") and Path(info["html"]).exists():
                    d1.download_button("⬇️ Viewer to send the client (.html)", Path(info["html"]).read_bytes(),
                                       "quick_preview.html", "text/html", key="pv_html")
                if info.get("ply") and Path(info["ply"]).exists():
                    d2.download_button("⬇️ Quick splats (.ply)", Path(info["ply"]).read_bytes(),
                                       "quick_preview_splats.ply", key="pv_ply")
        if frag is not None:
            frag(run_every=2)(preview_panel)()
        else:
            preview_panel()

        def hand_over(auto_align: bool):
            paths = [s_.path for s_ in sess.shots]
            srv.stop(); ss.pop("live_server", None)
            ss["inputs"] = paths
            ss["section_boxes"] = {p_: b_ for p_, b_ in section_boxes.items() if p_ in set(paths)}
            ss["thumbs"] = thumbs_for(paths)
            ss["workdir"] = ss["live_dir"]
            for k in ("rec", "rec_aligned", "out_dir", "dense", "object_masks", "object_points"):
                ss.pop(k, None)
            ss["auto_align"] = auto_align
            ss["live_msg"] = (f"Capture finished on the phone: {len(paths)} photos. Aligning them now — open ② Align."
                              if auto_align else f"{len(paths)} photos sent to ① Inputs — go to ② Align.")

        def watch_finish():
            # the phone tapped ✓ Done: take the photos and start aligning, no clicks needed
            if sess.finished and len(sess.shots) >= 3:
                hand_over(True)
                st.rerun()
        if frag is not None:
            frag(run_every=2)(watch_finish)()

        b1, b2 = st.columns(2)
        if b1.button("✅ Use these photos → ② Align", type="primary", disabled=len(sess.shots) < 3):
            hand_over(True); st.rerun()
        if b2.button("Stop session"):
            srv.stop(); ss.pop("live_server", None); st.rerun()

with t_in:
    st.markdown('<div class="an-step">Add the photos (or a video) of one subject or site. 60–80 % overlap between neighbouring shots works best.</div>', unsafe_allow_html=True)
    c1, c2 = st.columns([2, 1])
    with c1:
        image_files = st.file_uploader("Photos", type=["jpg", "jpeg", "png", "webp", "tif", "tiff"], accept_multiple_files=True)
    with c2:
        video_files = st.file_uploader("Videos", type=["mp4", "mov", "m4v", "avi", "mkv", "webm", "3gp"], accept_multiple_files=True)
    if video_files:
        st.markdown("**Subject sections** (optional): the parts of each video that really show the subject")
        for vf_ in video_files:
            section_picker(vf_)
            video_tools_panel(vf_)
    if ss.get("vt_note"):
        st.success(ss.pop("vt_note"))
    if st.button("Load inputs", type="primary", disabled=not (image_files or video_files)) and not cpu_busy():
        tmp = Path(work_dir.make(prefix="alignner_"))
        src = tmp / "input"; src.mkdir()
        paths = []
        with st.spinner("Preparing…"):
            for f in image_files or []:
                p_ = src / Path(f.name).name
                p_.write_bytes(f.getvalue()); paths.append(str(p_))
            mode = {"Auto-detect": "auto", "Camera moves round it": "orbit", "Object spins (turntable)": "turntable",
                    "Edited video (reviews, ads)": "footage"}[video_mode]
            section_boxes = {}
            for vf in video_files or []:
                bar = st.progress(0.0)
                secs_ = video_sections(vf)
                try:
                    res = extract_frames(vf.getvalue(), vf.name, max_frames, mode, src,
                                         progress=lambda f, m: bar.progress(min(1.0, f), m), subject=keep_subject,
                                         sections=secs_ or None, removals=video_removals(vf) or None)
                except ValueError as e:
                    st.error(str(e)); continue
                paths += res.paths
                section_boxes.update(res.boxes)
                st.caption(f"{vf.name}: {len(res.paths)} frames from {res.frames_in_video:,}"
                           + (" · turntable — background removed" if res.turntable else "")
                           + (f" · edited video: {res.info.get('shots_used', 0)} of {res.info.get('shots', 0)} shots used"
                              + (" · on-screen logos/captions hidden" if res.info.get("overlay_share") else "")
                              + (f" · kept the main subject ({res.info['subject_shots']} shots), dropped "
                                 f"{res.info.get('dropped', 0)} other frames" if res.info.get("subject_shots") else "")
                              if res.info.get("mode") == "footage" else "")
                           + (f" · {res.skipped_blurry} blurry stretch(es) skipped" if res.skipped_blurry else "")
                           + (f" · left out what you marked in {res.info['left_out']['frames']} frames"
                              if res.info.get("left_out") else "")
                           + (" · only your sections: " + ", ".join(
                               f"{x['frames']} from {fmt_time(x['start'])}–{fmt_time(x['end'])}" for x in res.info["sections"])
                              if res.info.get("sections") else ""))
            if use_selection and len(paths) > 2:
                sel = IntelligentImageSelector(min_sharpness_for_review=review_threshold).analyze(paths)
                ss["selection"] = sel
                paths = sel.selected_paths
            ss["inputs"] = paths
            ss["section_boxes"] = {p_: b_ for p_, b_ in section_boxes.items() if p_ in set(paths)}
            ss["thumbs"] = thumbs_for(paths)
            ss["workdir"] = str(tmp)
            ss.pop("photo_boxes", None); ss.pop("pbox_cuts", None)
            for k in ("rec", "rec_aligned", "out_dir"):
                ss.pop(k, None)
        st.success(f"{len(paths)} images ready — go to ② Align.")

    inputs = ss.get("inputs", [])
    if inputs:
        rec = ss.get("rec")
        q = {Path(x.name).name: x for x in rec_quality(rec)} if rec else {}
        reg = sum(1 for x in q.values() if x.registered)
        st.caption(f"{len(inputs)} images" + (f" · {reg} placed" if rec else ""))
        if ss.get("frames_zip_for") != inputs:
            ss.pop("frames_zip", None)
        if "frames_zip" in ss:
            st.download_button(f"⬇️ Download these {len(inputs)} frames (.zip)", ss["frames_zip"],
                               "alignner_frames.zip", "application/zip", key="dl_frames")
        elif st.button(f"📦 Get these {len(inputs)} frames as a .zip", key="mk_frames_zip"):
            buf_ = io.BytesIO()
            with zipfile.ZipFile(buf_, "w", zipfile.ZIP_STORED) as z_:
                for p_ in inputs:
                    if Path(p_).exists():
                        z_.write(p_, Path(p_).name)
            ss["frames_zip"], ss["frames_zip_for"] = buf_.getvalue(), list(inputs)
            st.rerun()
        # one block of at most 48 pictures: drawing all 714 kept the page busy for minutes
        from src.thumb_grid import PER_PAGE, grid_html, page_slice, pages
        n_pages = pages(len(inputs))
        page = 1
        if n_pages > 1:
            page = st.number_input(f"Page (of {n_pages}, {PER_PAGE} photos each)", 1, n_pages, 1, key="thumb_page")
        a_, b_ = page_slice(len(inputs), page)
        if n_pages > 1:
            st.caption(f"Photos {a_ + 1}–{b_} of {len(inputs)}")
        items = []
        for path in inputs[a_:b_]:
            name = Path(path).name
            info = q.get(name)
            cls = "" if not info else ("ok" if info.registered else "bad")
            badge = "" if not info else (f"✓ {info.observations}" if info.registered else "not placed")
            items.append((ss["thumbs"].get(path, ""), name, cls, badge))
        st.markdown(grid_html(items), unsafe_allow_html=True)

with t_align:
    inputs = ss.get("inputs", [])
    st.markdown('<div class="an-step">Finds matching features, places every camera and builds the sparse point cloud, then refines everything together (bundle adjustment).</div>', unsafe_allow_html=True)
    if not inputs:
        st.info("Add photos in ① Inputs first.")
    else:
        exclude = st.multiselect("Leave out images (optional)", [Path(x).name for x in inputs])
        obj_first = st.toggle(
            "Line up the object only (different places, days or distances)", ss.get("obj_first", False),
            key="obj_first",
            help="For one object filmed in more than one setup: moved or turned between them, in another spot, "
                 "closer or further, a different video. Alignner first works out which photos belong to which setup "
                 "(edited-video shots, subfolders, file names, capture times), finds the object in each setup and "
                 "cuts it out of every photo, then lines up only the object. The setups then join on the object "
                 "and not on the room or car park around it. Works best when each setup goes round the object.")
        if obj_first:
            from src.object_first import setups_of
            groups = setups_of([x for x in inputs if Path(x).name not in set(exclude)])
            counts = {}
            for g in groups.values():
                counts[g] = counts.get(g, 0) + 1
            st.caption("Setups found: " + " · ".join(f"{g} ({n})" for g, n in counts.items())
                       + ("" if len(counts) > 1 else ". Only one, so the object is found from what the cameras look at."))
        from src.photo_boxes import for_alignment
        use_paths = [x for x in inputs if Path(x).name not in set(exclude)]
        by_angle = st.toggle(
            "Place photos by their shot angle (turntable, studio shots)", ss.get("by_angle", False), key="by_angle",
            help="For a few photos far apart that don't line up from their features: a turntable, a car turning "
                 "in front of a camera that stays put, glossy studio shots. You select the object and say where "
                 "each photo was shot from; Alignner fits the cameras to the outlines and builds the shape.")
        if by_angle:
            shot_angle_panel(use_paths)
        elif obj_first:
            photo_box_picker(use_paths)
        vid_boxes = {k_: v_ for k_, v_ in (ss.get("section_boxes") or {}).items() if k_ in set(use_paths)}
        sec_boxes = for_alignment(ss.get("photo_boxes") or {}, vid_boxes, use_paths)
        if vid_boxes:
            st.caption(f"{len(vid_boxes)} box{'es' if len(vid_boxes) != 1 else ''} round the subject from your video "
                       "sections: " + ("the object is cut out starting from them." if obj_first else
                                       "turn on *Line up the object only* to select it starting from them."))
        go_btn = (not by_angle) and st.button(f"🚀 Align {len(inputs) - len(exclude)} images", type="primary")
        if ss.pop("auto_align", False):
            go_btn = True                    # capture finished on the phone: align straight away
            st.info("Started automatically: the phone finished the capture.")
        if go_btn and not cpu_busy() and ss.get("align_job") is None:
            paths = [x for x in inputs if Path(x).name not in set(exclude)]
            spec = {
                "paths": [str(x) for x in paths],
                "sfm": dict(detector=p["detector"], max_features=p["max_features"], ratio=p["ratio"],
                            min_inliers=p["min_inliers"], exhaustive_limit=exhaustive_limit,
                            sequential_window=window, focal_px=focal or None,
                            affine={"Auto": "auto", "On": True, "Off": False}[wide],
                            per_image_lens={"Auto": "auto", "On": True, "Off": False}[mixed],
                            diagnostics_dir=str(Path(ss["workdir"]) / "diagnostics") if diag else None),
            }
            shutil.rmtree(Path(ss["workdir"]) / "diagnostics", ignore_errors=True)   # no stale diagnostics
            ss.pop("object_first", None)
            if obj_first:
                spec["object_first"] = {
                    "cut_dir": str(Path(ss["workdir"]) / "object_first"),
                    "boxes": {k_: v_ for k_, v_ in sec_boxes.items() if k_ in paths} or None,
                    "fixed": finished_cutouts(paths) or None,
                }
            # the alignment runs in its own process: the page stays responsive and Stop can end it
            ss["align_job"] = align_job.start(str(Path(ss["workdir"]) / "align_job"), spec)
            ss.pop("align_msg", None)
        align_job_panel()
        if ss.get("align_msg"):
            kind, text = ss.pop("align_msg")
            (st.error if kind == "error" else st.warning)(text)
        rec = ss.get("rec")
        if rec:
            s = rec.stats()
            comps = T.components(rec)
            m = st.columns(5)
            m[0].metric("Cameras placed", f"{s['registered']}/{s['images']}")
            m[1].metric("Sparse points", f"{s['points']:,}")
            m[2].metric("Mean error", f"{s['mean_reprojection_error_px'] or 0:.2f} px", help="Under 1 px is excellent.")
            m[3].metric("Track length", f"{s['mean_track_length'] or 0:.1f} views")
            m[4].metric("Components", len(comps), help="Groups of photos that connect to each other. 1 is ideal.")
            if ss.get("object_first"):
                ofi = ss["object_first"]
                st.caption(ofi["summary"] + (f". Not found in: {', '.join(ofi['missing'][:10])}" if ofi["missing"] else ""))
                if ofi.get("diagnostics"):
                    with st.expander("Object-first diagnostic details"):
                        for note in ofi["diagnostics"]:
                            st.write(f"- {note}")
                if Path(ofi["sheet"]).exists():
                    with st.expander("The object as cut out of each photo"):
                        st.image(ofi["sheet"], **FULL)
            lens = " · ".join(f"{c.width}×{c.height}  f {c.f:.0f}px  k1 {c.k:+.3f}  k2 {c.k2:+.3f}" for c in rec.cameras.values())
            st.caption(f"Lens: {lens}")
            kept = rec.placed_paths() if hasattr(rec, "placed_paths") else {v.path for v in rec.registered_views}
            extra = getattr(rec, "extra", None) or []
            if extra:
                st.info(f"{sum(len(e.registered_views) for e in extra)} photo(s) kept as "
                        f"{len(extra)} separate component(s) that could not be joined into the main model. "
                        "They are exported beside sparse/0.")
            unplaced = [Path(v.path).name for v in rec.views if v.path not in kept]
            if unplaced:
                st.warning(f"{len(unplaced)} image(s) not placed: {', '.join(unplaced[:12])}{'…' if len(unplaced) > 12 else ''}. "
                           "Add photos in between, or leave them out and align again. For a few photos far apart "
                           "(a walk round a car, a turntable), turn on *Place photos by their shot angle*, select "
                           "the object on each photo with the box, lasso or brush, and every photo is placed; the "
                           "photos stay whole. There, *Fill in from the line-up* splits the photos into the groups "
                           "that line up, so you give one angle per group, not one per photo.")
            with st.expander("Alignment log"):
                st.code("\n".join(rec.log) or "—")
            diag_dir = Path(ss["workdir"]) / "diagnostics"
            if (diag_dir / "track_quality_summary.json").exists():
                with st.expander("Matching diagnostics"):
                    for f in ("track_quality_summary.json", "rejection_summary.json", "stage_summary.json"):
                        if (diag_dir / f).exists():
                            st.caption(f); st.json(json.loads((diag_dir / f).read_text()), expanded=False)
                    st.caption(f"All files: {diag_dir}")

with t_inspect:
    rec = ss.get("rec")
    if not rec:
        st.info("Align first.")
    else:
        c = st.columns([1, 1, 1, 1])
        show_cams = c[0].toggle("Cameras", True)
        show_pts = c[1].toggle("Points", True)
        pt_size = c[2].slider("Point size", 0.5, 4.0, 1.6, 0.1)
        max_pts = c[3].select_slider("Max points shown", [10000, 30000, 60000, 120000], 60000)
        dense = ss.get("dense")
        use_dense = dense is not None and st.toggle("Show dense cloud", True)
        st.plotly_chart(scene_figure(rec, show_cams, show_pts, max_pts, pt_size, dense if use_dense else None),
                        key="inspect_scene_chart", **FULL)
        st.caption("Camera dots are coloured by their error: green = sharp fit, red = poor fit or worth re-shooting.")
        st.subheader("Quality analysis")
        rows = [{"Image": x.name, "Placed": "✓" if x.registered else "✗", "Features": x.features,
                 "3D points seen": x.observations, "Error (px)": None if x.mean_error_px is None else round(x.mean_error_px, 3),
                 "Coverage": f"{x.coverage * 100:.0f}%"} for x in rec_quality(rec)]
        rows.sort(key=lambda r: (r["Placed"] == "✓", -(r["Error (px)"] or 99)))
        st.dataframe(rows, hide_index=True, height=320, **FULL)
        st.caption("Coverage = how much of the frame has matched points. Low coverage or high error images are the first to re-shoot or leave out.")

        from src.reconstruction_advisor import diagnose
        advisor_hit = ss.get("_reconstruction_advisor")
        if not advisor_hit or advisor_hit[0] != _rec_key(rec):
            advisor_hit = (_rec_key(rec), diagnose(rec))
            ss["_reconstruction_advisor"] = advisor_hit
        advisor = advisor_hit[1]
        st.subheader("Reconstruction intelligence")
        a1, a2 = st.columns(2)
        a1.metric("Evidence confidence", f"{advisor['confidence']:.0f}/100")
        a2.metric("Angular coverage", f"{advisor['angular_coverage'] * 100:.0f}%")
        st.caption("Confidence is an evidence heuristic, not a probability or a guarantee of accuracy.")
        labels = {
            "insufficient_evidence": "Not enough evidence yet",
            "missing_visual_information": "Missing viewing information",
            "camera_pose_or_track_risk": "Camera pose or track risk",
            "geometry_underconstrained": "Geometry is underconstrained",
            "well_supported": "No major evidence gap detected",
        }
        st.write(f"**Finding:** {labels.get(advisor['diagnosis'], advisor['diagnosis'])}")
        direction = advisor.get("next_photo_direction")
        if direction:
            st.info(f"Next useful capture direction: approximately {direction['azimuth_deg']:.0f}° azimuth, "
                    f"{direction['elevation_deg']:.0f}° elevation.")
        for advice in advisor["recommendations"]:
            st.markdown(f"- {advice}")

        st.subheader("✨ Quick client preview")
        st.caption("A fast spin-around preview of this alignment to show a client (a few minutes on the CPU; uses "
                   "the dense cloud from ④ Scene if you built one). The full-quality model still comes from "
                   "⑤ Export → Brush or ⑥ Make splats.")
        if st.button("Make quick preview", key="ins_pv") and not cpu_busy():
            from src.quick_preview import make_quick_preview
            bar = st.progress(0.0, "Starting…")
            try:
                ss["inspect_preview"] = make_quick_preview(
                    rec, str(Path(ss.get("workdir") or work_dir.make()) / "quick_preview"), dense=ss.get("dense"),
                    progress=lambda f, m: bar.progress(min(1.0, f), m))
            except Exception as e:
                st.error(f"Preview failed: {e}")
        pv = ss.get("inspect_preview")
        if pv and Path(pv["dir"]).exists():
            frames = sorted(Path(pv["dir"]).glob("frame_*.jpg"))
            if frames:
                k = st.slider("Spin", 0, len(frames) - 1, 0, key="ins_pv_k")
                st.image(str(frames[k]), **FULL)
                d1, d2 = st.columns(2)
                d1.download_button("⬇️ Viewer to send the client (.html)", Path(pv["html"]).read_bytes(),
                                   "quick_preview.html", "text/html", key="ins_pv_html")
                d2.download_button("⬇️ Quick splats (.ply)", Path(pv["ply"]).read_bytes(),
                                   "quick_preview_splats.ply", key="ins_pv_ply")
                if DESKTOP and st.button("📂 Open the viewer in the browser", key="ins_pv_open"):
                    import webbrowser
                    webbrowser.open(Path(pv["html"]).resolve().as_uri())

with t_scene:
    rec = ss.get("rec")
    if not rec:
        st.info("Align first.")
    else:
        st.markdown('<div class="an-step">Orient, scale and tidy the model. Cameras and points change together, so the export stays exact.</div>', unsafe_allow_html=True)
        log = ss.setdefault("scene_log", [])
        a, b = st.columns(2)
        with a:
            st.markdown("**Level & centre**")
            up = st.radio("Up axis", ["Y-up (Fumoca, three.js, Brush)", "Z-up (RealityScan, Blender)"], horizontal=False)
            centre = st.checkbox("Move the subject to the origin", True)
            if st.button("Level scene"):
                info = T.level_scene(rec, up_axis="y" if up.startswith("Y") else "z", center=centre)
                log.append(f"Levelled ({info['up_axis']}-up){' and centred' if centre else ''}")
                from src.measure_ui import current_scale, store_scale
                sc_ = current_scale()
                sc_.up_axis = info["up_axis"]
                store_scale(sc_)
            st.markdown("**Georeference from photo GPS**")
            st.caption("Drone and phone photos carry GPS. This scales the model to metres and orients it east-north-up.")
            if st.button("Use GPS"):
                try:
                    info = T.georeference_from_gps(rec)
                    log.append(f"Georeferenced from {info['images_with_gps']} GPS photos · fit {info['rms_m']:.2f} m RMS")
                    from src.splat_measure import scale_from_gps
                    from src.measure_ui import store_scale
                    span = 1.0
                    if rec.points:
                        X_ = np.array([t_.xyz for t_ in rec.points])
                        span = float(np.linalg.norm(np.percentile(X_, 95, 0) - np.percentile(X_, 5, 0)))
                    store_scale(scale_from_gps(info["rms_m"], span, up_axis="z"))
                except ValueError as e:
                    st.error(str(e))
            st.markdown("**Real size from the scale sheet**")
            st.caption("Print the sheet at 100% (check its line measures 100 mm), lay it flat next to the object "
                       "on the same surface, and shoot so it shows in several photos. Alignner finds its markers, "
                       "puts the model in metres standing on that surface, and measures the object.")
            from src import measure as MS
            st.download_button("⬇️ Scale sheet (A4 PDF)", MS.sheet_pdf(), "alignner_scale_sheet.pdf",
                               "application/pdf", key="scale_sheet_pdf")
            if st.button("📏 Find the sheet and measure", key="measure_sheet"):
                bar = st.progress(0.0)
                try:
                    m = MS.scale_from_sheet(rec, progress=lambda f, msg: bar.progress(min(1.0, f), msg))
                    ss["measurement"] = m
                    log.append(m.summary())
                    from src.splat_measure import scale_from_sheet_result
                    from src.measure_ui import store_scale
                    store_scale(scale_from_sheet_result(m.error_mm, up_axis="z"))
                except MS.SheetNotFound as e:
                    st.error(str(e))
                bar.empty()
            m = ss.get("measurement")
            if m is not None and any(m.summary() in x for x in log):
                if m.length_cm is not None:
                    c1, c2, c3 = st.columns(3)
                    c1.metric("Length", f"{m.length_cm:.1f} cm"); c2.metric("Width", f"{m.width_cm:.1f} cm")
                    c3.metric("Height", f"{m.height_cm:.1f} cm")
                else:
                    st.info("The model is now in metres, but too few points stand above the sheet's surface to "
                            "measure the object. Build the dense cloud, or add photos of the object.")
                st.caption(f"Sheet seen in {m.photos_with_sheet} photos, {m.markers} of 4 markers, fit error "
                           f"{m.error_mm:.1f} mm. Sizes come from the sparse points, from the 1st to the 99th "
                           "percentile, so very thin parts can come out slightly short.")
        with b:
            st.markdown("**Define distance**")
            reg = rec.registered_views
            names = [Path(v.path).name for v in reg]
            if len(reg) >= 2:
                ia = st.selectbox("Camera A", range(len(reg)), format_func=lambda i: names[i])
                ib = st.selectbox("Camera B", range(len(reg)), index=min(1, len(reg) - 1), format_func=lambda i: names[i])
                metres = st.number_input("Real distance between them (m)", 0.0, 10000.0, 1.0, 0.01)
                if st.button("Apply scale"):
                    try:
                        sc = T.define_distance(rec, reg[ia].id, reg[ib].id, metres)
                        log.append(f"Scaled ×{sc:.4f} so {names[ia]} ↔ {names[ib]} = {metres} m")
                        from src.splat_measure import scale_from_camera_distance
                        from src.measure_ui import current_scale, store_scale
                        store_scale(scale_from_camera_distance(sc, metres, up_axis=current_scale().up_axis))
                    except ValueError as e:
                        st.error(str(e))
            st.markdown("**Clean sparse cloud**")
            min_track = st.slider("Keep points seen in at least N photos", 2, 6, 2)
            strength = st.select_slider("Outlier removal", ["Off", "Gentle", "Normal", "Strong"], "Normal")
            crop = st.checkbox("Crop to the main region (drops far-away strays)", True)
            if st.button("Clean points"):
                std = {"Off": None, "Gentle": 3.5, "Normal": 2.5, "Strong": 1.8}[strength]
                n = T.clean_points(rec, min_track=min_track, outlier_k=8 if std else 0, outlier_std=std or 0)
                if crop and rec.points:
                    lo, hi = T.robust_bounds(rec, 1, 99)
                    pad = (hi - lo) * 0.15
                    n += T.crop_to_region(rec, lo - pad, hi + pad)
                log.append(f"Removed {n:,} weak/stray points ({len(rec.points):,} left)")
        st.markdown("**Dense cloud — see the real object**")
        st.caption("Stereo-matches neighbouring photos, keeps only surfaces several photos agree on, then "
                   "fine-tunes every point until it looks the same in all photos — a dense, accurate, coloured "
                   "cloud (like RealityScan / OpenMVS). Brush can start training from it.")
        dq = st.radio("Detail", ["Preview", "Normal", "High"], index=1, horizontal=True)
        precise = st.toggle("Precise surfaces (photo-consistency refinement)", True,
                            help="About 5× more accurate surfaces; takes a few times longer.")
        if st.button("Build dense cloud", type="primary") and not cpu_busy():
            # (photo size, pixel step, point spacing across the scene)
            side, step, vox_n = {"Preview": (700, 2, 500), "Normal": (1000, 1, 1000), "High": (1600, 1, 1400)}[dq]
            bar = st.progress(0.0)
            try:
                vox = None
                if sum(1 for v in rec.views if IncrementalSfM._shot_of(v.path)) >= 0.5 * len(rec.views):
                    # edited video shot in several places: space points by the subject's size,
                    # not the whole multi-location scene
                    from src.quick_preview import _orbit_frame
                    vox = 0.55 * _orbit_frame(rec)[3] * 2 / (0.7 * vox_n)
                ss["dense"] = densify(rec, max_side=side, step=step, voxels_across=vox_n, voxel=vox, refine=precise, progress=lambda f, m: bar.progress(min(1.0, f), m))
                ss["dense_log_len"] = len(log)
                log.append(f"Dense cloud: {len(ss['dense']):,} points from {ss['dense'].pairs_used} photo pairs")
            except ValueError as e:
                st.error(str(e))
        if ss.get("dense") is not None and ss.get("dense_log_len", -1) < len(log) - 1:
            ss.pop("dense", None)                    # model changed after the dense build
            st.info("The scene changed — build the dense cloud again.")
        if log:
            st.success(" · ".join(log[-3:]))
            if ss.get("export_log_len") != len(log):
                ss.pop("export_zip", None)          # scene changed → export must be prepared again
        if st.button("↺ Reset scene edits"):
            ss["rec"] = copy.deepcopy(ss["rec_aligned"]); ss["scene_log"] = []; ss.pop("export_zip", None); ss.pop("dense", None)
            for k_ in ("scale_record", "measurements", "pick_index", "pick_index_key", "measurement"):
                ss.pop(k_, None)
            st.rerun()
        st.plotly_chart(scene_figure(rec, True, True, 40000, 1.6, ss.get("dense")), key="scene_tab_chart", **FULL)
        from src.measure_ui import panel as measure_panel
        measure_panel(rec, ss.get("dense"), ss.get("out_dir"), key="scene")

        # ── mask the main object (the product) once → cut out in every photo
        st.markdown("**🎯 Mask the main object**")
        st.caption("Drag a box round the product on one photo. Alignner finds it in 3D (minus the table or "
                   "ground it stands on) and cuts it out of every photo, back and sides included. The export "
                   "then gives Brush transparent-background photos of just the product. Works best after the "
                   "dense cloud above.")
        from src.masking import views_of, masks_from_3d, overlay as mask_overlay
        vs = views_of(rec)
        names = [Path(p_).name for p_ in vs.paths]
        pick = st.selectbox("Photo to mark", range(len(names)), format_func=lambda k: names[k], key="mask_pick")
        img_full = cv2.imread(vs.paths[pick])[:, :, ::-1]
        sc_ = 900 / max(img_full.shape[:2])
        small = cv2.resize(img_full, None, fx=sc_, fy=sc_, interpolation=cv2.INTER_AREA)
        figm = go.Figure(go.Image(z=small))
        figm.update_layout(dragmode="select", margin=dict(l=0, r=0, t=0, b=0), height=int(small.shape[0] * 0.8),
                           xaxis=dict(visible=False), yaxis=dict(visible=False))
        ev = st.plotly_chart(figm, key=f"mask_box_{pick}", on_select="rerun", selection_mode="box", **FULL)
        box = None
        try:
            bx = ev.selection.box[0] if ev and ev.selection and ev.selection.box else None
            if bx:
                xs, ys = sorted(bx["x"]), sorted(bx["y"])
                box = (xs[0] / sc_, ys[0] / sc_, xs[1] / sc_, ys[1] / sc_)
        except (AttributeError, KeyError, IndexError, TypeError):
            box = None
        boxes = ss.setdefault("mask_boxes", [])
        b1_, b2_ = st.columns([1, 2])
        if b1_.button("➕ Add this box", disabled=box is None, key="mask_add"):
            boxes.append((pick, box)); st.rerun()
        b2_.caption("Drag on the photo to draw a box, then *Add this box*. Add boxes on a few sides "
                    "(front, back, side) for a complete object, or on any photo where the cut-out is wrong."
                    if box is None else f"Box: {int(box[2] - box[0])}×{int(box[3] - box[1])} px on {names[pick]}")
        if boxes:
            st.caption("Boxes: " + " · ".join(f"{names[i_]}" for i_, _ in boxes))
            if st.button("Remove the boxes", key="mask_rm"):
                ss["mask_boxes"] = []; st.rerun()
        use_boxes = boxes + ([(pick, box)] if box is not None and (pick, box) not in boxes else [])
        if st.button(f"Find it in all photos ({len(use_boxes)} box{'es' if len(use_boxes) != 1 else ''})",
                     type="primary", disabled=not use_boxes, key="mask_go"):
            pts = ss["dense"].points.astype(np.float64) if ss.get("dense") is not None else \
                np.array([t_.xyz for t_ in rec.points])
            bar = st.progress(0.0, "Finding the object…")
            try:
                masks, obj = masks_from_3d(vs, pts, use_boxes, return_points=True,
                                           progress=lambda f, m: bar.progress(min(1.0, f), m))
                ss["object_masks"] = masks; ss["object_points"] = obj; ss["object_use"] = True
                ss.pop("export_zip", None)
            except Exception as e:
                st.error(f"Couldn't find the object: {e}")
        if ss.get("object_masks"):
            masks = ss["object_masks"]
            found = sum(1 for m_ in masks.values() if m_.mean() > 0.002)
            st.success(f"Product found in {found}/{len(masks)} photos ({len(ss['object_points']):,} 3D points).")
            ss["object_use"] = st.toggle("Use the cut-outs (export, Brush: product only)", ss.get("object_use", True),
                                         key="mask_use")
            shown = list(masks)[:: max(1, len(masks) // 18)][:18]
            cols = st.columns(6)
            for k, p_ in enumerate(shown):
                cols[k % 6].image(mask_overlay(p_, masks[p_], side=260), caption=Path(p_).name, **FULL)
            if st.button("Clear the mask", key="mask_clear"):
                for k in ("object_masks", "object_points", "object_use"):
                    ss.pop(k, None)
                st.rerun()

with t_export:
    rec = ss.get("rec")
    if not rec:
        st.info("Align first.")
    else:
        out_dir = Path(ss["out_dir"])
        st.markdown('<div class="an-step">The COLMAP folder opens directly in Brush (and gsplat, Nerfstudio, COLMAP). Scene edits from ④ are included.</div>', unsafe_allow_html=True)
        dense = ss.get("dense")
        start = st.radio("Starting points for Brush", [
            "Brush-ready: even, clean, small gaps filled (recommended)",
            "Everything: sparse + full dense cloud",
            "Sparse points only"], index=0,
            help="Brush trains faster and cleaner from evenly spread points that already cover the object.")
        fit_pts = brush_plan()[1]["start_points"]
        target = st.select_slider("Brush-ready size",
                                  sorted({80_000, 100_000, 120_000, 150_000, 200_000, 300_000, 500_000, 800_000, fit_pts}),
                                  fit_pts, format_func=lambda n: f"{n // 1000}k points") if start.startswith("Brush") else None
        if dense is None and not start.startswith("Sparse"):
            st.caption("Tip: build the dense cloud in ④ Scene first — the Brush-ready cloud uses it to fill the surface.")
        add_dense = dense is not None and start.startswith("Everything")
        even_colour = st.toggle("Even out exposure & colour between photos", True,
                                help="Phones change exposure and white balance between shots (constantly in video). "
                                     "Brush turns that into haze and floaters. Each photo gets a gentle colour "
                                     "correction so the same surface has the same colour everywhere.")
        fill_side = st.toggle("Fill the side nobody filmed (mirror)", False,
                              help="For symmetric things — cars, bottles, most products. Finds the object's mirror line "
                                   "from its own 3D shape and adds mirrored cameras looking at the side that was never "
                                   "filmed (each real photo flipped). Real photos always win where they exist. Exports the "
                                   "object only (cut out — found automatically if you didn't mask it).")
        brush_opts = brush_settings(out_dir)
        export_sig = json.dumps([start, target, add_dense, even_colour, fill_side,
                                 bool(ss.get("object_masks") and ss.get("object_use")),
                                 len(ss.get("scene_log", [])), id(rec), id(dense)])
        b_ = st.columns([1, 1, 1, 1])
        prep = b_[0].button("Prepare export", help="Writes the COLMAP folder to download or open in Brush yourself.")
        from src import brush_job as _bj
        busy_ = _bj.running() is not None
        build = b_[1].button("🖌️ Build the splat", type="primary", disabled=not brush_opts["exe"] or busy_
                             or (brush_opts["plan"]["cpu"] and not brush_opts["plan"]["auto"]),
                             help="Prepares the export if anything changed, trains it in Brush on this computer's "
                                  "graphics and brings the splat back here. No exporting or importing in between.")
        in_app = b_[2].button("🪟 Open in the Brush app", disabled=not (brush_opts["exe"] and DESKTOP),
                              help="Prepares the export if anything changed and opens the Brush app itself with "
                                   "its window, so you set up the steps and every setting there and watch it train. "
                                   "Load the file Alignner shows below. The finished splat stays in Brush; export it "
                                   "from there.")
        stale = ss.get("export_sig") != export_sig or "export_zip" not in ss or not out_dir.exists()
        if prep or ((build or in_app) and stale):
            if out_dir.exists():
                shutil.rmtree(out_dir)
            with st.spinner("Writing COLMAP model and images…"):
                extra, binfo = None, None
                rec_out = rec
                if ss.get("object_masks") and ss.get("object_use"):
                    # product only: cut-out photos (transparent background) and only the
                    # product's points, so Brush trains on nothing else
                    from src.masking import write_cutouts, keep_near, object_spacing
                    cut = write_cutouts(ss["object_masks"], str(Path(ss["workdir"]) / "cutouts"))
                    rec_out = copy.deepcopy(rec)
                    for v in rec_out.views:
                        v.path = cut.get(v.path, v.path)
                    obj = ss["object_points"]; rad = 3 * object_spacing(obj) or 1e-3
                    if rec_out.points:
                        keep = keep_near(np.array([t_.xyz for t_ in rec_out.points]), obj, rad)
                        rec_out.points = [t_ for t_, k_ in zip(rec_out.points, keep) if k_]
                    if dense is not None:
                        km = keep_near(dense.points.astype(np.float64), obj, rad)
                        dense = DenseCloud(points=dense.points[km], colors=dense.colors[km],
                                           support=dense.support[km], pairs_used=dense.pairs_used)
                rec_main, rec = rec, rec_out
                if start.startswith("Brush"):
                    try:
                        bp, bc, binfo = brush_cloud(rec, dense, target=target)
                        extra = (bp, bc)
                    except ValueError as e:
                        st.error(str(e))
                elif add_dense:
                    extra = (dense.points, dense.colors)
                corr, cinfo = (None, None)
                if even_colour:
                    from src.color import estimate_color_correction, recolor_points
                    corr, cinfo = estimate_color_correction(rec)
                    if not cinfo.get("applied") or cinfo.get("gain_spread_p90", 0) < 0.02:
                        corr = None                      # photos already match: copy them untouched
                    else:
                        recolor_points(rec, corr)
                info = export_colmap(rec, str(out_dir), extra_points=extra, color_correction=corr)
                rec = rec_main
                if corr:
                    info["colour"] = cinfo
                if binfo:
                    write_ply(str(out_dir / "brush_points.ply"), DenseCloud(points=extra[0], colors=extra[1], support=np.zeros(len(extra[0]), np.int32), pairs_used=0))
                    ss["export_brush"] = (out_dir / "brush_points.ply").read_bytes()
                    info["brush"] = binfo
                else:
                    ss.pop("export_brush", None)
                if dense is not None:
                    write_ply(str(out_dir / "dense_points.ply"), dense)
                    ss["export_dense"] = (out_dir / "dense_points.ply").read_bytes()
                else:
                    ss.pop("export_dense", None)
                report = {**rec.stats(), **info, "scene_edits": ss.get("scene_log", []),
                          "cameras": [{"id": c.id, "width": c.width, "height": c.height, "f": c.f, "k1": c.k, "k2": c.k2} for c in rec.cameras.values()]}
                ss.pop("fill_preview", None)
                if fill_side:
                    from src.complete import fill_hidden_side, preview as fill_preview
                    tmp_fill = out_dir.parent / (out_dir.name + "_filled")
                    try:
                        fr = fill_hidden_side(str(out_dir), str(tmp_fill))
                        report["fill"] = {k: v for k, v in fr.__dict__.items() if k != "out"}
                        info["fill"] = report["fill"]
                        if fr.out:                     # filled: the object-only folder replaces the export
                            shutil.rmtree(out_dir); shutil.move(str(tmp_fill), str(out_dir))
                            ss["fill_preview"] = fill_preview(str(out_dir), str(out_dir.parent / "fill_preview.jpg"))
                            ss.pop("export_brush", None); ss.pop("export_dense", None)
                    except ValueError as e:
                        st.warning(f"Couldn't fill the hidden side: {e}")
                (out_dir / "alignner_report.json").write_text(json.dumps(report, indent=2))
                from src.measure_ui import current_scale
                from src.splat_measure import write_export_sidecars
                write_export_sidecars(out_dir, current_scale(), ss.get("measurements"))
                ss["export_zip"] = zip_folder(out_dir)
                ss["export_ply"] = (out_dir / "sparse_points.ply").read_bytes()
                ss["export_info"] = info
                ss["export_log_len"] = len(ss.get("scene_log", []))
                ss["export_sig"] = export_sig
        if "export_zip" in ss:
            info = ss["export_info"]
            b = info.get("brush")
            st.success(f"{info['images']} cameras · {info['points']:,} sparse points"
                       + (f" + {b['points']:,} Brush-ready points (even spacing, {b['gaps_filled']:,} gaps filled)" if b else (f" + {info['dense_points']:,} dense" if info.get('dense_points') else ""))
                       + (" · images undistorted for training" if info["undistorted"] else "")
                       + (f" · exposure evened (colour mismatch {info['colour']['colour_error_before']:.0f} → "
                          f"{info['colour']['colour_error_after']:.0f})" if info.get("colour") else ""))
            fi = info.get("fill")
            if fi:
                if fi.get("skipped"):
                    st.info(fi["skipped"])
                else:
                    st.success(f"Hidden side filled: {fi['mirrored']} mirrored cameras added to {fi['real']} real ones · "
                               f"seen all round {fi['coverage_before'] * 100:.0f}% → {fi['coverage_after'] * 100:.0f}% "
                               f"· object {fi['info'].get('object_from', '')}")
                if ss.get("fill_preview") and Path(ss["fill_preview"]).exists():
                    st.image(ss["fill_preview"], caption="From above: real cameras (green), mirrored cameras (magenta)", width=420)
            c = st.columns(4)
            if ss.get("export_brush"):
                c[3].download_button("⬇️ Brush-ready cloud (.ply)", ss["export_brush"], "brush_points.ply")
            elif ss.get("export_dense"):
                c[3].download_button("⬇️ Dense cloud (.ply)", ss["export_dense"], "dense_points.ply")
            c[0].download_button("⬇️ COLMAP folder for Brush (.zip)", ss["export_zip"], "alignner_colmap.zip", "application/zip", type="primary")
            c[1].download_button("⬇️ Sparse point cloud (.ply)", ss["export_ply"], "sparse_points.ply")
            c[2].download_button("⬇️ Report (.json)", (out_dir / "alignner_report.json").read_bytes(), "alignner_report.json")
            st.caption("Unzip, then open the `colmap` folder in Brush. It contains `images/` and `sparse/0/`.")
            if DESKTOP:
                if st.button("📂 Save to folder & open it", type="primary", key="save_export"):
                    dst = save_folder("brush_project")
                    shutil.copytree(out_dir, dst, dirs_exist_ok=True)
                    ss["saved_export"] = str(dst)
                    open_folder(dst)
                if ss.get("saved_export"):
                    st.info(f"Saved to {ss['saved_export']} — open this folder in Brush (it has `images/` and `sparse/0/`).")
        if build and "export_zip" in ss:
            build_in_brush(out_dir, brush_opts)
        brush_job_panel()
        if ss.get("brush_error"):
            st.error(ss.pop("brush_error"))
        if in_app and "export_zip" in ss:
            from src import brush_run
            own_ = out_dir / "alignner_splats.ply"
            try:
                with st.spinner("Getting the photos ready and opening Brush…"):
                    z_ = brush_run.open_app(str(out_dir), str(out_dir.parent / "brush_app_run"), exe=brush_opts["exe"],
                                            start_ply=str(own_) if brush_opts.get("own") and own_.exists() else None)
                ss["brush_app_zip"] = str(z_)
                open_folder(z_.parent)
            except brush_run.BrushError as e:
                st.error(str(e))
        if ss.get("brush_app_zip"):
            st.info("Brush is opening in its own window. In Brush, load "
                    f"`{Path(ss['brush_app_zip']).name}` (or the `data` folder next to it) from the folder that just opened "
                    f"({Path(ss['brush_app_zip']).parent}). Brush then shows its settings: set the steps and "
                    "anything else, press Start, and watch it train. Export the splat from Brush when it's done.")
        show_brush_result(brush_opts, out_dir)

st.markdown("---")
st.caption("Alignner · incremental SfM + bundle adjustment · RootSIFT · MAGSAC · Schur-complement LM · COLMAP export")


with t_splat:
    st.markdown('<div class="an-step">CPU-first splat creation and refinement, with optional experimental CUDA 2DGS refinement when a compatible GPU environment is installed. Alignner builds oriented surface splats from the dense cloud and trains against the source photos; the CPU path remains available on ordinary computers.</div>', unsafe_allow_html=True)
    exp_dir = Path(ss["out_dir"]) if ss.get("out_dir") else None
    if not ss.get("export_zip") or exp_dir is None or not exp_dir.exists():
        st.info("Prepare the export in ⑤ first (with the dense cloud built in ④ for solid splats).")
    else:
        if not (exp_dir / "dense_points.ply").exists() and not (exp_dir / "shot_angles.json").exists():
            st.warning("This export has no dense cloud — splats will be thin. Build the dense cloud in ④ Scene and "
                       "prepare the export again.")
        c1, c2 = st.columns(2)
        backend_label = c1.radio("Refinement engine", ["CPU · portable", "GPU · 2DGS (experimental)"],
                                 index=0, help="CPU works on ordinary computers. GPU uses an optional CUDA + gsplat surface rasterizer.")
        polish_backend = "gpu" if backend_label.startswith("GPU") else "cpu"
        gpu_ready, gpu_message = False, "GPU capability has not been checked."
        if polish_backend == "gpu":
            try:
                from src.splat_polish_gpu import gpu_status
                gpu_ready, gpu_message = gpu_status()
            except Exception as exc:  # noqa: BLE001
                gpu_message = str(exc)
            if gpu_ready:
                c1.success(f"CUDA available: {gpu_message}")
                gpu_quality = c1.radio("GPU refinement", ["Balanced · 500 steps", "High detail · 1,500 steps"], index=0)
                steps = 500 if gpu_quality.startswith("Balanced") else 1500
                polish_width = c1.select_slider("GPU training image width", [320, 480, 640, 800, 960], value=640)
            else:
                c1.warning(f"GPU refinement is unavailable: {gpu_message}")
                c1.caption("Install CUDA-enabled PyTorch and gsplat; see GPU_REFINEMENT.md. CPU mode remains available.")
                steps, polish_width = 0, 480
            polish_crop, max_growth = 200, 1.0
        else:
            cpu_fit = brush_plan()[1]
            quality = c1.radio("CPU refinement", ["Quick preview", "Balanced", "High quality", "Photo finish", "Maximum"],
                               index=2,
                               help="High quality is the default because Quick preview does not train the splats. Higher settings take longer; compare them using the same held-out photos.")
            if quality == "Quick preview":
                st.warning("Quick preview skips photo-based splat refinement (0 training steps). It is only a fast geometry preview and must not be treated as a finished splat or compared with Brush.")
            profiles = {
                "Quick preview": (0, 480, 200, 1.0),
                "Balanced": (300, 480, 200, 1.4),
                "High quality": (1000, 480, 240, 1.6),
                "Photo finish": (800, 640, 256, 1.6),
                "Maximum": (1800, 560, 280, 1.8),
            }
            steps, polish_width, polish_crop, max_growth = profiles[quality]
        if polish_backend == "cpu":
            with st.expander("CPU performance and quality controls"):
                polish_width = st.select_slider("Refinement image width", [320, 400, 480, 560, 640],
                                                value=polish_width,
                                                help="Lower widths are faster and use less RAM. Keep this identical when comparing refinement settings.")
                polish_crop = st.select_slider("Random training crop", [160, 200, 240, 280, 320],
                                               value=polish_crop,
                                               help="Smaller crops reduce CPU work per step. Larger crops give each step more scene context.")
                max_growth = st.select_slider("Maximum splat growth", [1.0, 1.2, 1.4, 1.6, 1.8],
                                              value=max_growth,
                                              help="Caps CPU densification relative to the initial splat count. Higher values use more RAM.")
        by_angle_exp = (exp_dir / "shot_angles.json").exists()
        hold = c2.toggle("Score on unseen photos", not by_angle_exp, disabled=by_angle_exp,
                         help="Every 8th photo is kept out of splat making and used to score the result "
                              "(the standard test for splat trainers). Turn off to use every photo. Off for shot-angle builds, where every photo is a whole side.")
        surround = c2.toggle("Whole scene (floor and room)", True,
                             help="Also makes splats for what's around the object: the floor is continued as a "
                                  "plane and the room as a distant backdrop, coloured from the photos. Without it "
                                  "everything the dense cloud missed stays empty (black).")
        cleanup = c2.toggle("Trim spikes", True, help="Cuts needle-shaped splats back. (Floater removal is in ⑦; "
                                                  "on Alignner's own splats it removed splats that help.)")
        n_pts = None
        try:
            from src.splat_make import read_point_ply
            if (exp_dir / "dense_points.ply").exists():
                n_pts = len(read_point_ply(str(exp_dir / "dense_points.ply"))[0])
        except Exception:  # noqa: BLE001
            pass
        if steps and n_pts:
            est = steps * 3.3 * max(0.3, n_pts / 1_000_000) * (polish_width / 480) ** 2 * (polish_crop / 200) ** 2 / max(1, (os.cpu_count() or 2) / 2)
            c1.caption(f"About {est / 60:.0f} min for {n_pts:,} points (rough CPU estimate) · {polish_width}px · {steps:,} steps")
        score_width = st.select_slider("Held-out scoring resolution", [320, 400, 480, 640],
                                       value=480, key="splat_score_width",
                                       help="Higher is more discriminating but takes longer on the CPU. Keep fixed across comparisons.")
        other = st.file_uploader("Compare with another splat (.ply from Brush, Postshot, …) — optional", type=["ply"],
                                 key="cmp_ply")
        if st.button("Make splats", type="primary", disabled=(polish_backend == "gpu" and not gpu_ready)) and not cpu_busy():
            from src.splat_make import splats_from_export, write_splat_ply, load_colmap
            from src.splat_eval import score
            bar = st.progress(0.0)
            try:
                sp, sinfo = splats_from_export(str(exp_dir), polish_steps=steps, hold_out=hold, clean=cleanup,
                                               surroundings=surround, polish_width=polish_width,
                                               polish_crop=polish_crop, max_growth=max_growth,
                                               polish_backend=polish_backend,
                                               progress=lambda f, m: bar.progress(min(1.0, f), m))
                out_ply = exp_dir / "alignner_splats.ply"
                write_splat_ply(str(out_ply), sp)
                ss["splat_out"] = {"path": str(out_ply), "info": sinfo}
                if hold and sinfo.get("test", 0) > 0:
                    files = {"Alignner": str(out_ply)}
                    if other is not None:
                        op = exp_dir / "compare_other.ply"
                        op.write_bytes(other.getvalue())
                        files[Path(other.name).stem] = str(op)
                    cmp_dir = exp_dir / "splat_scores"
                    score_width = st.session_state.get("splat_score_width", 480)
                    with st.spinner(f"Scoring on the unseen photos at {score_width}px…"):
                        ss["splat_out"]["score"] = score(load_colmap(str(exp_dir)), files, width=score_width,
                                                         save_dir=str(cmp_dir))
                    ss["splat_out"]["score_width"] = score_width
                    ss["splat_out"]["cmp_dir"] = str(cmp_dir)
                elif hold:
                    ss["splat_out"]["score_warning"] = "This capture has no held-out photo; the only photo was kept for training."
            except ValueError as e:
                st.error(str(e))
        res = ss.get("splat_out")
        if res:
            if res.get("score_warning"):
                st.info(res["score_warning"])
            info = res["info"]
            if info.get("warning"):
                st.warning(info["warning"])
            if info.get("polish_steps", 0) > 0:
                st.caption(f"Photo-trained refinement: {info['polish_steps']:,} steps · {info.get('polish_backend', 'unknown backend')}")
            else:
                st.warning("This is an untrained geometry preview, not a finished photo-trained splat. Select a CPU refinement quality profile and run Make splats again.")
            if info.get("gpu_refinement"):
                gpu = info["gpu_refinement"]
                st.caption(f"GPU 2DGS · {gpu['steps']:,} steps · {gpu['effective_width']}px · "
                           f"peak VRAM {gpu['peak_vram_gb']:.2f}/{gpu['vram_budget_gb']:.2f} GB")
            st.success(f"{info['splats']:,} splats from {info['points']:,} points ({info['source']}), "
                       f"{info['train']} photos" + (f", {info['test']} held out for scoring" if info.get("test") else "")
                       + (f" · {info['clean']}" if info.get("clean") else ""))
            if info.get("source") == "dense cloud":
                st.caption(f"Dense export selected: {info.get('dense_points', info['points']):,} points · "
                           f"COLMAP sparse reference: {info.get('sparse_points', 0):,} points. "
                           "The dense export is used even when filtering leaves fewer points than the sparse model.")
            else:
                st.caption(f"No usable dense_points.ply was selected · using {info.get('sparse_points', info['points']):,} "
                           "COLMAP sparse points. Export the dense cloud for final surface splats.")
            for c_ in info.get("closeups") or []:
                if c_.get("placed"):
                    st.caption(f"Close-up {Path(c_['file']).name}: added ({'matched' if c_['placed'] == 'matched' else 'from your box'}, "
                               f"{c_['features']} matching features, {c_['splats']:,} detail splats)")
                else:
                    st.caption(f"Close-up {Path(c_['file']).name}: left out, {c_['note']}")
            if res.get("score"):
                rows = [{"Splat": n, "PSNR avg": round(r["psnr"], 2), "PSNR worst": round(r.get("psnr_min", r["psnr"]), 2),
                         "SSIM avg": round(r["ssim"], 3), "SSIM worst": round(r.get("ssim_min", r["ssim"]), 3),
                         "PSNR where it draws": round(r.get("psnr_covered", 0), 2),
                         "Coverage": f"{r.get('coverage', 0):.0%}", "Splats": f"{r['splats']:,}"}
                        for n, r in sorted(res["score"].items(), key=lambda x: -x[1]["psnr"])]
                st.dataframe(rows, hide_index=True, **FULL)
                st.caption(f"CPU evaluation at {res.get('score_width', 480)}px. Higher is better. Keep the held-out split and resolution identical across runs.")
                with st.expander("Per-photo held-out diagnostics"):
                    per_rows = [{"Splat": name, "Photo": view["image"], "PSNR": round(view["psnr"], 2),
                                 "SSIM": round(view["ssim"], 3),
                                 "PSNR where it draws": round(view.get("psnr_covered", 0), 2),
                                 "Coverage": f"{view['coverage']:.0%}"}
                                for name, result in res["score"].items() for view in result.get("per_view", []) if not view.get("skipped")]
                    if per_rows:
                        st.dataframe(per_rows, hide_index=True, **FULL)
                    report_file = Path(res["cmp_dir"]) / "score_report.json"
                    if report_file.exists():
                        st.download_button("Download held-out score report (.json)", report_file.read_bytes(),
                                           "alignner_score_report.json")
                imgs = sorted(Path(res["cmp_dir"]).glob("compare_*.jpg"))[:3]
                if imgs:
                    st.caption("Unseen photo │ " + " │ ".join(res["score"].keys()))
                    for im in imgs:
                        st.image(str(im), **FULL)
            data = Path(res["path"]).read_bytes()
            cc = st.columns(2)
            cc[0].download_button("⬇️ Alignner splats (.ply)", data, "alignner_splats.ply", type="primary")
            if DESKTOP and cc[1].button("📂 Save to folder & open it", key="save_splats"):
                dst = save_folder("alignner_splats")
                (dst / "alignner_splats.ply").write_bytes(data)
                ss["saved_splats"] = str(dst)
                open_folder(dst)
            if ss.get("saved_splats"):
                st.info(f"Saved to {ss['saved_splats']} — opens in Fumoca, SuperSplat or Brush.")
        from src.measure_ui import panel as measure_panel
        measure_panel(ss.get("rec"), ss.get("dense"), exp_dir, key="splat")

with t_clean:
    st.markdown('<div class="an-step">After Brush has trained (in ⑤ or on its own), clean its splat here. Spikes and needles are trimmed, '
                'blown-up halos shrunk, invisible haze and floaters removed — every other property (colour, '
                'spherical harmonics, rotation) is kept exactly.</div>', unsafe_allow_html=True)
    made = (ss.get("brush_out") or {}).get("raw")
    use_made = bool(made and Path(made).exists()) and st.toggle(
        "Clean the splat Brush made in ⑤", True, key="clean_use_brush",
        help="Turn off to drop in another splat file instead.")
    up = None if use_made else st.file_uploader("Trained splat (.ply)", type=["ply"], key="splat_in")
    c1, c2 = st.columns(2)
    strength = c1.slider("Clean strength", 0, 100, 70,
                         help="Higher = stricter: shorter allowed needles, smaller allowed halos, more haze removed.")
    floaters = c2.toggle("Remove floaters", True, help="Splats hanging in the air away from the object.")
    if (up is not None or use_made) and st.button("Clean splats", type="primary"):
        with st.spinner("Cleaning…"):
            tmpd = Path(work_dir.make(prefix="alignner_clean_"))
            stem = "brush_splat" if use_made else Path(up.name).stem
            src_p, dst_p = tmpd / "in.ply", tmpd / f"{stem}_clean.ply"
            src_p.write_bytes(Path(made).read_bytes() if use_made else up.getvalue())
            try:
                data, head = read_splat_ply(str(src_p))
                out, rep_ = clean_splats(data, strength=strength, remove_floaters=floaters)
                write_splat_ply(str(dst_p), out, head)
                ss["clean_out"] = (dst_p.name, dst_p.read_bytes(), rep_.as_text())
            except ValueError as e:
                st.error(str(e))
            finally:
                shutil.rmtree(tmpd, ignore_errors=True)
    if ss.get("clean_out"):
        name, data_, text = ss["clean_out"]
        st.success(text)
        cc = st.columns(2)
        cc[0].download_button("⬇️ Clean splat (.ply)", data_, name, type="primary")
        if DESKTOP and cc[1].button("📂 Save to folder & open it", key="save_clean"):
            dst = save_folder("clean_splat")
            (dst / name).write_bytes(data_)
            ss["saved_clean"] = str(dst / name)
            open_folder(dst)
        if ss.get("saved_clean"):
            st.info(f"Saved to {ss['saved_clean']}")

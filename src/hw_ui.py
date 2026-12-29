"""The Auto hardware panel shown beside the splat settings (⑤ Brush studio and ⑥ Make splats)."""
from __future__ import annotations

import os

import streamlit as st

from . import hw_adapt, hw_detect


def auto_default() -> bool:
    return os.environ.get("ALIGNNER_HW_AUTO", "1").strip().lower() not in ("0", "off", "false", "no")


def _keep(store: str, key: str) -> None:
    st.session_state[store] = st.session_state[key]


def _mirror(store: str, key: str, default):
    """Several panels share one stored value; each widget copies it before it is drawn."""
    ss = st.session_state
    ss.setdefault(store, default)
    ss[key] = ss[store]
    return {"key": key, "on_change": _keep, "args": (store, key)}


def _recheck() -> None:
    hw_adapt.get_state(force=True)


def panel(where: str, backend: str):
    """Draw the panel. Returns (settings for this page's backend, the computer's own choice),
    or (None, None) when Auto is off."""
    ss = st.session_state
    on = st.toggle("Auto: fit splat settings to this computer", **_mirror("hw_auto", f"hw_auto_{where}", auto_default()),
                   help="Alignner checks the processor, memory and graphics and picks settings that suit them. "
                        "Turn off to use the usual manual settings.")
    if not on:
        return None, None
    try:
        with st.spinner("Checking this computer…"):
            state = hw_adapt.get_state()
        table, bench = state["table"], state["bench"]
        hw = state["hw"]
        st.caption(f"Detected: {hw_detect.describe(hw)}.")
        tiers = list(table["tiers"])
        labels = {t: table["tiers"][t].get("label", t) for t in tiers}
        tier = ss.get("hw_tier") if ss.get("hw_tier") in tiers else None
        base = hw_adapt.choose(hw, table, bench, tier=tier)
        presets = list(table["tiers"][base["tier"]]["presets"])
        if ss.get("hw_preset") not in presets:
            ss["hw_preset"] = base["preset"]
        preset = st.radio("Preset", presets, horizontal=True, format_func=lambda p: hw_adapt.preset_label(table, p),
                          **_mirror("hw_preset", f"hw_preset_{where}", base["preset"]))
        chosen = hw_adapt.choose(hw, table, bench, tier=tier, preset=preset)
        cfg = hw_adapt.choose(hw, table, bench, tier=tier, preset=preset, backend=backend)
        st.caption(f"Chosen: {hw_adapt.summary(chosen)}.")
        if cfg["backend"] != chosen["backend"]:
            st.caption(f"If you use this instead: {hw_adapt.summary(cfg)}.")
        for n in dict.fromkeys(chosen["notes"] + cfg["notes"]):
            st.caption(n)
        for n in (hw.get("notes") or [])[:3]:
            st.caption(f"One hardware check didn't work ({n}).")

        with st.expander("Override Auto settings"):
            opts = ["auto"] + tiers
            if ss.get("hw_tier") not in opts:
                ss["hw_tier"] = "auto"
            st.selectbox("Hardware level", opts, format_func=lambda t: "Picked automatically" if t == "auto" else labels[t],
                         **_mirror("hw_tier", f"hw_tier_{where}", "auto"))
            if bench:
                st.caption(f"Speed test: {bench.get('cpu_score', 0):.0f} rounds/s"
                           + (" (remembered from an earlier check)." if bench.get("cached") else "."))
            if st.checkbox("Set my own numbers", key=f"hw_custom_{where}"):
                tag = f"{where}_{cfg['tier']}_{cfg['preset']}"
                gpu = backend == "brush-gpu"
                c1, c2 = st.columns(2)

                def num(col, label, name, lo, hi, step=1):
                    v = int(cfg[name])
                    return col.number_input(label, min(lo, v), max(hi, v), v, step=step, key=f"hw_{name}_{tag}")
                o = {"steps": num(c1, "Training steps", "steps", 500 if gpu else 0, 1_000_000 if gpu else 20_000,
                                  500 if gpu else 50),
                     "resolution": num(c2, "Training resolution (px)", "resolution", 320 if gpu else 160,
                                       8192 if gpu else 1280, 80),
                     "splat_budget": num(c1, "Splat budget", "splat_budget", 10_000, 10_000_000, 50_000),
                     "sh_degree": num(c2, "View-colour detail (SH degree)", "sh_degree", 0, 3 if gpu else 1)}
                if not gpu:
                    o["threads"] = num(c1, "CPU threads", "threads", 1, max(1, int(hw.get("threads") or 1)))
                cfg = hw_adapt.choose(hw, table, bench, tier=cfg["tier"], preset=preset, override=o)
                st.caption(f"Using: {hw_adapt.summary(cfg)}.")
        st.button("Re-check hardware", key=f"hw_recheck_{where}", on_click=_recheck,
                  help="Look at the hardware again and rerun the short speed test.")
        return cfg, chosen
    except Exception as e:  # noqa: BLE001 — never let detection break the page
        st.caption(f"Auto settings aren't available ({type(e).__name__}: {e}). The usual settings are used.")
        return None, None


def make_cpu_splats(folder: str, cfg: dict, **kw):
    """splats_from_export with Auto settings, stepping down when memory runs short."""
    from .splat_make import splats_from_export
    state = hw_adapt.get_state()
    table, total = state["table"], state["hw"].get("ram_gb")
    seen = []

    def go(c):
        mon = hw_adapt.Monitor(table, total)
        seen[:] = [mon]
        return splats_from_export(folder, **hw_adapt.cpu_kwargs(c, table), guard=mon.check, **kw)
    (sp, info), used, notes = hw_adapt.run_adaptive(go, cfg, table, total_gb=total)
    notes = list(notes) + [f"{e}: polishing was eased off." for e in seen[0].events]
    info["auto"] = hw_adapt.summary(used)
    if notes:
        info["adapt_notes"] = notes
    return sp, info

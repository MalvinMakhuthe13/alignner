"""The Auto switch: on by default, shows what was found, can be overridden, re-checked and turned off."""
import sys
from pathlib import Path

import pytest

pytest.importorskip("streamlit")
from streamlit.testing.v1 import AppTest  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src import hw_adapt as A, hw_detect as H  # noqa: E402


def page():
    import streamlit as st
    from src import hw_ui
    a, _ = hw_ui.panel("one", "cpu")
    b, _ = hw_ui.panel("two", "brush-gpu")
    st.session_state["got"] = (a, b)


@pytest.fixture
def checks(tmp_path, monkeypatch):
    monkeypatch.setenv("ALIGNNER_HOME", str(tmp_path))
    monkeypatch.delenv("ALIGNNER_HW_AUTO", raising=False)
    monkeypatch.delenv("ALIGNNER_HW_PRESETS", raising=False)
    calls = []
    hw = {"os": "Windows", "arch": "amd64", "cpu": "Intel Core i5-7500", "cores": 4, "threads": 4, "avx2": True,
          "avx512": False, "neon": False, "ram_gb": 15.9, "ram_avail_gb": 11.0,
          "gpus": [H.gpu("Intel HD Graphics 630")], "notes": []}
    monkeypatch.setattr(H, "detect", lambda *a: calls.append(1) or dict(hw))
    monkeypatch.setattr(A, "benchmark", lambda s: {"cpu_score": 25.0})
    monkeypatch.setattr(A, "_STATE", None)
    return calls


def test_auto_panel(checks):
    at = AppTest.from_function(page, default_timeout=30).run()
    assert not at.exception
    assert at.toggle(key="hw_auto_one").value is True
    text = " ".join(c.value for c in at.caption)
    assert "i5-7500" in text and "CPU trainer, Balanced" in text
    cpu, gpu = at.session_state["got"]
    assert cpu["tier"] == "cpu_mid" and gpu["backend"] == "brush-gpu"

    at = at.radio(key="hw_preset_one").set_value("quality").run()
    assert at.session_state["got"][0]["preset"] == "quality" and at.radio(key="hw_preset_two").value == "quality"

    at = at.selectbox(key="hw_tier_one").set_value("cpu_low").run()
    assert at.session_state["got"][0]["tier"] == "cpu_low"
    at = at.checkbox(key="hw_custom_one").check().run()
    at = at.number_input(key="hw_steps_one_cpu_low_quality").set_value(250).run()
    assert at.session_state["got"][0]["steps"] == 250

    at = at.button(key="hw_recheck_one").click().run()
    assert not at.exception and len(checks) == 2

    at = at.toggle(key="hw_auto_two").set_value(False).run()
    assert at.session_state["got"] == (None, None) and at.toggle(key="hw_auto_one").value is False

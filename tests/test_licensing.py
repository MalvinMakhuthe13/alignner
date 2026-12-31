import base64, json, time
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from src.licensing import activate_license, issue_license, license_status, require_feature, verify_license

def _keys(monkeypatch, tmp_path):
    private = Ed25519PrivateKey.generate()
    public = private.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    monkeypatch.setenv("ALIGNNER_LICENSE_PUBLIC_KEY", base64.urlsafe_b64encode(public).decode().rstrip("="))
    monkeypatch.setenv("ALIGNNER_LICENSE_FILE", str(tmp_path / "license.json"))
    return private

def test_signed_live_capture_license_can_be_activated(monkeypatch, tmp_path):
    private = _keys(monkeypatch, tmp_path); monkeypatch.setenv("ALIGNNER_REQUIRE_LICENSE", "1")
    token = issue_license({"customer": "Test Customer", "features": ["live_capture"],
                           "issued_at": int(time.time()), "expires_at": int(time.time()) + 3600}, private)
    payload = activate_license(json.dumps(token).encode())
    status = license_status("live_capture")
    assert payload["customer"] == "Test Customer" and status["allowed"] and status["licensed"]
    assert require_feature("live_capture")["license_id"] == payload["license_id"]

def test_wrong_feature_is_blocked_when_required(monkeypatch, tmp_path):
    private = _keys(monkeypatch, tmp_path); monkeypatch.setenv("ALIGNNER_REQUIRE_LICENSE", "1")
    token = issue_license({"customer": "Viewer Only", "features": ["viewer"],
                           "issued_at": int(time.time()), "expires_at": int(time.time()) + 3600}, private)
    (tmp_path / "license.json").write_text(json.dumps(token))
    assert not license_status("live_capture")["allowed"]
    with pytest.raises(PermissionError): require_feature("live_capture")

def test_expired_license_is_rejected(monkeypatch, tmp_path):
    private = _keys(monkeypatch, tmp_path)
    token = issue_license({"customer": "Expired", "features": ["live_capture"],
                           "issued_at": int(time.time()) - 7200, "expires_at": int(time.time()) - 3600}, private)
    with pytest.raises(ValueError, match="expired"): verify_license(token, feature="live_capture")

def test_local_mode_does_not_require_a_license(monkeypatch, tmp_path):
    monkeypatch.delenv("ALIGNNER_REQUIRE_LICENSE", raising=False)
    monkeypatch.delenv("ALIGNNER_LICENSE_PUBLIC_KEY", raising=False)
    monkeypatch.delenv("ALIGNNER_LICENSE_PUBLIC_KEY_FILE", raising=False)
    monkeypatch.setenv("ALIGNNER_LICENSE_FILE", str(tmp_path / "missing.json"))
    status = license_status("live_capture")
    assert status["allowed"] and not status["licensed"] and not status["required"]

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


@pytest.mark.parametrize("field,value", [
    ("version", True),
    ("issued_at", True),
    ("expires_at", True),
    ("not_before", True),
    ("expires_at", float("inf")),
    ("features", ["live_capture", ""]),
    ("features", ["live_capture", "live_capture"]),
])
def test_signed_malformed_payloads_are_rejected(monkeypatch, tmp_path, field, value):
    private = _keys(monkeypatch, tmp_path)
    body = {
        "version": 1,
        "license_id": "test-license",
        "customer": "Test Customer",
        "issued_at": int(time.time()),
        "expires_at": int(time.time()) + 3600,
        "features": ["live_capture"],
    }
    body[field] = value
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    token = {
        "payload": base64.urlsafe_b64encode(encoded).decode().rstrip("="),
        "signature": base64.urlsafe_b64encode(private.sign(encoded)).decode().rstrip("="),
    }
    with pytest.raises(ValueError):
        verify_license(token, feature="live_capture")


@pytest.mark.parametrize("features", [[], [""], ["live_capture", "live_capture"], [1]])
def test_issuer_rejects_invalid_feature_entitlements(features):
    with pytest.raises(ValueError, match="feature"):
        issue_license({"customer": "Test Customer", "features": features}, Ed25519PrivateKey.generate())


def test_issuer_rejects_blank_customer():
    with pytest.raises(ValueError, match="customer"):
        issue_license({"customer": "  ", "features": ["live_capture"]}, Ed25519PrivateKey.generate())


def test_issuer_rejects_boolean_timestamps():
    with pytest.raises(ValueError, match="timestamp"):
        issue_license({"customer": "Test Customer", "features": ["live_capture"], "issued_at": True},
                      Ed25519PrivateKey.generate())


@pytest.mark.parametrize("token", [
    {"payload": "%%%", "signature": "%%%"},
    {"payload": "e30", "signature": "%%%"},
])
def test_malformed_base64_is_reported_as_value_error(monkeypatch, tmp_path, token):
    _keys(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="base64"):
        verify_license(token)


@pytest.mark.parametrize("raw", [b"{", b"not-json", b""])
def test_malformed_license_json_is_reported_as_value_error(monkeypatch, tmp_path, raw):
    _keys(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="JSON"):
        verify_license(raw)


@pytest.mark.parametrize("payload", [None, [], "not-an-object"])
def test_issuer_requires_mapping_payload(payload):
    with pytest.raises(TypeError, match="dictionary"):
        issue_license(payload, Ed25519PrivateKey.generate())


def test_verifier_rejects_non_finite_clock(monkeypatch, tmp_path):
    private = _keys(monkeypatch, tmp_path)
    token = issue_license({"customer": "Test", "features": ["live_capture"]}, private)
    with pytest.raises(ValueError, match="finite"):
        verify_license(token, now=float("nan"))



def test_verifier_rejects_boolean_clock(monkeypatch, tmp_path):
    private = _keys(monkeypatch, tmp_path)
    token = issue_license({"customer": "Test", "features": ["live_capture"]}, private)
    with pytest.raises(ValueError, match="finite"):
        verify_license(token, now=True)


def test_activation_rejects_invalid_json_without_writing_license(monkeypatch, tmp_path):
    _keys(monkeypatch, tmp_path)
    with pytest.raises(ValueError, match="JSON"):
        activate_license(b"{")
    assert not (tmp_path / "license.json").exists()

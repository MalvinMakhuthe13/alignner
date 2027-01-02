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



def test_license_keygen_refuses_same_private_and_public_path(tmp_path):
    from argparse import Namespace
    from tools.license_admin import keygen

    path = tmp_path / "publisher.pem"
    with pytest.raises(ValueError, match="different"):
        keygen(Namespace(private_key=str(path), public_key=str(path)))
    assert not path.exists()


def test_license_keygen_never_overwrites_an_existing_public_key(tmp_path):
    from argparse import Namespace
    from tools.license_admin import keygen

    private_path = tmp_path / "private" / "publisher.pem"
    public_path = tmp_path / "public" / "publisher.pem"
    public_path.parent.mkdir()
    public_path.write_text("existing public key", encoding="utf-8")
    with pytest.raises(FileExistsError):
        keygen(Namespace(private_key=str(private_path), public_key=str(public_path)))
    assert public_path.read_text(encoding="utf-8") == "existing public key"
    assert not private_path.exists()


def test_license_keygen_creates_distinct_parseable_keypair_with_private_permissions(tmp_path):
    from argparse import Namespace
    from tools.license_admin import keygen

    private_path = tmp_path / "private" / "publisher.pem"
    public_path = tmp_path / "public" / "publisher.pem"
    keygen(Namespace(private_key=str(private_path), public_key=str(public_path)))
    private = serialization.load_pem_private_key(private_path.read_bytes(), password=None)
    public = serialization.load_pem_public_key(public_path.read_bytes())
    assert private.public_key().public_bytes(
        serialization.Encoding.Raw, serialization.PublicFormat.Raw
    ) == public.public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    assert private_path.stat().st_mode & 0o777 == 0o600



def test_license_keygen_never_overwrites_an_existing_private_key(tmp_path):
    from argparse import Namespace
    from tools.license_admin import keygen

    private_path = tmp_path / "private" / "publisher.pem"
    public_path = tmp_path / "public" / "publisher.pem"
    private_path.parent.mkdir()
    private_path.write_text("existing private key", encoding="utf-8")
    with pytest.raises(FileExistsError):
        keygen(Namespace(private_key=str(private_path), public_key=str(public_path)))
    assert private_path.read_text(encoding="utf-8") == "existing private key"
    assert not public_path.exists()


def test_capture_server_enforces_live_capture_entitlement_at_service_boundary(monkeypatch, tmp_path):
    from src import licensing
    from src.capture_server import CaptureServer
    from src.live import LiveCapture

    def deny(feature):
        assert feature == "live_capture"
        raise PermissionError("licence required")

    monkeypatch.setattr(licensing, "require_feature", deny)
    with pytest.raises(PermissionError, match="licence required"):
        CaptureServer(LiveCapture(str(tmp_path / "capture")), https=False)


def test_license_issue_never_overwrites_an_existing_customer_file(tmp_path):
    from types import SimpleNamespace
    from tools.license_admin import issue

    private = Ed25519PrivateKey.generate()
    private_path = tmp_path / "publisher.pem"
    private_path.write_bytes(private.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption()))
    output = tmp_path / "customer.json"
    output.write_text("previous customer licence", encoding="utf-8")
    args = SimpleNamespace(private_key=str(private_path), expires="2035-01-01",
                           customer="New Customer", features="live_capture", output=str(output))
    with pytest.raises(FileExistsError):
        issue(args)
    assert output.read_text(encoding="utf-8") == "previous customer licence"


def test_capture_server_token_fsync_failure_leaves_no_partial_token(monkeypatch, tmp_path):
    from src import capture_server
    from src.capture_server import CaptureServer
    from src.live import LiveCapture

    session = LiveCapture(str(tmp_path / "capture"))

    def fail_fsync(_fd):
        raise OSError("simulated token storage failure")

    monkeypatch.setattr(capture_server.os, "fsync", fail_fsync)
    with pytest.raises(OSError, match="simulated token storage failure"):
        CaptureServer(session, https=False)
    assert not (session.folder / "capture_token").exists()
    assert not (session.folder / "capture_token.tmp").exists()

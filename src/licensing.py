"""Offline, cryptographically signed Alignner feature licences.

The publisher's Ed25519 private key stays outside this repository and offline.
Customers receive a signed JSON licence; the application contains only a public key.
"""
from __future__ import annotations
import base64, json, os, time, uuid
from pathlib import Path
from typing import Optional
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")

def _unb64(value: str) -> bytes:
    return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))

def license_file_path() -> Path:
    return Path(os.environ.get("ALIGNNER_LICENSE_FILE", str(Path.home() / ".alignner" / "license.json"))).expanduser()

def _public_key():
    raw, path = os.environ.get("ALIGNNER_LICENSE_PUBLIC_KEY"), os.environ.get("ALIGNNER_LICENSE_PUBLIC_KEY_FILE")
    if raw:
        key = (serialization.load_pem_public_key(raw.encode()) if "BEGIN PUBLIC KEY" in raw
               else Ed25519PublicKey.from_public_bytes(_unb64(raw)))
    elif path:
        key = serialization.load_pem_public_key(Path(path).expanduser().read_bytes())
    else:
        return None
    if not isinstance(key, Ed25519PublicKey):
        raise ValueError("Alignner licence public key must be Ed25519.")
    return key

def issue_license(payload: dict, private_key) -> dict:
    """Sign a payload using an Ed25519 private-key object or PEM file."""
    if isinstance(private_key, (str, Path, bytes)):
        raw = Path(private_key).read_bytes() if isinstance(private_key, (str, Path)) else private_key
        private_key = serialization.load_pem_private_key(raw, password=None)
    if not isinstance(private_key, Ed25519PrivateKey):
        raise TypeError("private_key must be an Ed25519 private key.")
    body = dict(payload)
    body.setdefault("version", 1); body.setdefault("license_id", str(uuid.uuid4()))
    body.setdefault("issued_at", int(time.time())); body.setdefault("features", ["live_capture"])
    if not isinstance(body.get("features"), list) or not body["features"]:
        raise ValueError("A licence must contain at least one feature.")
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":")).encode()
    return {"payload": _b64(encoded), "signature": _b64(private_key.sign(encoded))}

def verify_license(token, *, feature: Optional[str] = None, now: Optional[float] = None) -> dict:
    """Verify signature, validity window and feature entitlement."""
    key = _public_key()
    if key is None:
        raise ValueError("No Alignner licence public key is configured.")
    if isinstance(token, (str, bytes)):
        token = json.loads(token)
    if not isinstance(token, dict) or not isinstance(token.get("payload"), str) or not isinstance(token.get("signature"), str):
        raise ValueError("Licence file has an invalid format.")
    encoded = _unb64(token["payload"])
    try:
        key.verify(_unb64(token["signature"]), encoded)
    except InvalidSignature as exc:
        raise ValueError("Licence signature is invalid.") from exc
    payload = json.loads(encoded)
    if payload.get("version") != 1:
        raise ValueError("Unsupported licence version.")
    features = payload.get("features")
    if not isinstance(features, list) or not all(isinstance(x, str) for x in features):
        raise ValueError("Licence features are invalid.")
    current = time.time() if now is None else float(now)
    issued, expires, not_before = payload.get("issued_at"), payload.get("expires_at"), payload.get("not_before")
    if issued is not None and (not isinstance(issued, (int, float)) or issued > current + 300):
        raise ValueError("Licence issue time is invalid.")
    if not_before is not None and (not isinstance(not_before, (int, float)) or current < not_before):
        raise ValueError("Licence is not active yet.")
    if expires is not None and (not isinstance(expires, (int, float)) or current > expires):
        raise ValueError("Licence has expired or has an invalid expiry.")
    if feature and feature not in features and "*" not in features:
        raise ValueError(f"Licence does not include the {feature!r} feature.")
    if not payload.get("license_id") or not payload.get("customer"):
        raise ValueError("Licence is missing its customer or licence ID.")
    return payload

def license_status(feature: str) -> dict:
    """Return entitlement; local development stays enabled unless enforcement is on."""
    required = os.environ.get("ALIGNNER_REQUIRE_LICENSE", "").strip().lower() in {"1", "true", "yes", "on"}
    try:
        configured = _public_key() is not None
    except Exception as exc:
        return {"allowed": not required, "licensed": False, "required": required, "configured": False, "reason": str(exc)}
    path = license_file_path()
    if not path.is_file():
        return {"allowed": not required, "licensed": False, "required": required, "configured": configured,
                "reason": "No licence file is installed."}
    try:
        payload = verify_license(path.read_bytes(), feature=feature)
        return {"allowed": True, "licensed": True, "required": required, "configured": configured,
                "license_id": payload["license_id"], "customer": payload["customer"],
                "expires_at": payload.get("expires_at"), "features": payload["features"], "reason": "Licence is valid."}
    except Exception as exc:
        return {"allowed": not required, "licensed": False, "required": required, "configured": configured, "reason": str(exc)}

def require_feature(feature: str) -> dict:
    status = license_status(feature)
    if not status["allowed"]:
        raise PermissionError(f"Alignner {feature} access is not licensed: {status['reason']}")
    return status

def activate_license(data: bytes, *, feature: str = "live_capture") -> dict:
    """Verify a supplied licence before storing it locally."""
    payload = verify_license(json.loads(data), feature=feature)
    path = license_file_path(); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(json.loads(data), indent=2), encoding="utf-8")
    os.replace(temp, path)
    try: path.chmod(0o600)
    except OSError: pass
    return payload

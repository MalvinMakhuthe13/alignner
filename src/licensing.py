"""Offline, cryptographically signed Alignner feature licences.

The publisher's Ed25519 private key stays outside this repository and offline.
Customers receive a signed JSON licence; the application contains only a public key.
"""
from __future__ import annotations
import base64, binascii, json, math, os, time, uuid
from pathlib import Path
from typing import Optional
from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey, Ed25519PublicKey

def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).decode("ascii").rstrip("=")

def _unb64(value: str) -> bytes:
    if not isinstance(value, str) or not value or any(ch.isspace() for ch in value):
        raise ValueError("Licence contains invalid base64 data.")
    try:
        return base64.b64decode(value + "=" * (-len(value) % 4), altchars=b"-_", validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("Licence contains invalid base64 data.") from exc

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
    if not isinstance(payload, dict):
        raise TypeError("payload must be a dictionary.")
    body = dict(payload)
    body.setdefault("version", 1); body.setdefault("license_id", str(uuid.uuid4()))
    body.setdefault("issued_at", int(time.time())); body.setdefault("features", ["live_capture"])
    if type(body.get("version")) is not int or body["version"] != 1:
        raise ValueError("Unsupported licence version.")
    customer = body.get("customer")
    if not isinstance(customer, str) or not customer.strip():
        raise ValueError("A licence must name a customer.")
    features = body.get("features")
    if (not isinstance(features, list) or not features
            or any(not isinstance(x, str) or not x.strip() for x in features)
            or len(set(features)) != len(features)):
        raise ValueError("A licence must contain unique, non-empty feature names.")
    for field in ("issued_at", "not_before", "expires_at"):
        value = body.get(field)
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not math.isfinite(value)):
            raise ValueError(f"Licence {field} must be a finite timestamp.")
    if (body.get("issued_at") is not None and body.get("expires_at") is not None
            and body["expires_at"] < body["issued_at"]):
        raise ValueError("Licence expiry cannot precede its issue time.")
    if (body.get("not_before") is not None and body.get("expires_at") is not None
            and body["expires_at"] < body["not_before"]):
        raise ValueError("Licence expiry cannot precede its activation time.")
    if not isinstance(body.get("license_id"), str) or not body["license_id"].strip():
        raise ValueError("A licence must have a non-empty licence ID.")
    encoded = json.dumps(body, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return {"payload": _b64(encoded), "signature": _b64(private_key.sign(encoded))}

def verify_license(token, *, feature: Optional[str] = None, now: Optional[float] = None) -> dict:
    """Verify signature, validity window and feature entitlement."""
    key = _public_key()
    if key is None:
        raise ValueError("No Alignner licence public key is configured.")
    if isinstance(token, (str, bytes)):
        try:
            token = json.loads(token)
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise ValueError("Licence file is not valid JSON.") from exc
    if not isinstance(token, dict) or not isinstance(token.get("payload"), str) or not isinstance(token.get("signature"), str):
        raise ValueError("Licence file has an invalid format.")
    encoded = _unb64(token["payload"])
    try:
        key.verify(_unb64(token["signature"]), encoded)
    except InvalidSignature as exc:
        raise ValueError("Licence signature is invalid.") from exc
    try:
        payload = json.loads(encoded)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Licence payload is not valid JSON.") from exc
    if not isinstance(payload, dict):
        raise ValueError("Licence payload must be an object.")
    if type(payload.get("version")) is not int or payload["version"] != 1:
        raise ValueError("Unsupported licence version.")
    features = payload.get("features")
    if (not isinstance(features, list) or not features
            or any(not isinstance(x, str) or not x.strip() for x in features)
            or len(set(features)) != len(features)):
        raise ValueError("Licence features are invalid.")
    if isinstance(now, bool):
        raise ValueError("Licence verification time must be finite.")
    current = time.time() if now is None else float(now)
    if not math.isfinite(current):
        raise ValueError("Licence verification time must be finite.")
    issued, expires, not_before = payload.get("issued_at"), payload.get("expires_at"), payload.get("not_before")
    for field, value in (("issued_at", issued), ("expires_at", expires), ("not_before", not_before)):
        if value is not None and (isinstance(value, bool) or not isinstance(value, (int, float))
                                  or not __import__("math").isfinite(value)):
            raise ValueError(f"Licence {field} is invalid.")
    if issued is not None and issued > current + 300:
        raise ValueError("Licence issue time is invalid.")
    if not_before is not None and current < not_before:
        raise ValueError("Licence is not active yet.")
    if expires is not None and current > expires:
        raise ValueError("Licence has expired or has an invalid expiry.")
    if issued is not None and expires is not None and expires < issued:
        raise ValueError("Licence expiry precedes its issue time.")
    if not_before is not None and expires is not None and expires < not_before:
        raise ValueError("Licence expiry precedes its activation time.")
    if feature and feature not in features and "*" not in features:
        raise ValueError(f"Licence does not include the {feature!r} feature.")
    if (not isinstance(payload.get("license_id"), str) or not payload["license_id"].strip()
            or not isinstance(payload.get("customer"), str) or not payload["customer"].strip()):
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
    try:
        token = json.loads(data)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError("Licence file is not valid JSON.") from exc
    payload = verify_license(token, feature=feature)
    path = license_file_path(); path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + ".tmp")
    temp.write_text(json.dumps(json.loads(data), indent=2), encoding="utf-8")
    os.replace(temp, path)
    try: path.chmod(0o600)
    except OSError: pass
    return payload

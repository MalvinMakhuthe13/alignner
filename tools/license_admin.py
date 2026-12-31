"""Generate publisher keys and issue signed Alignner licences. Keep the private key offline."""
from __future__ import annotations
import argparse, json, os, sys, time, uuid
from datetime import date, datetime, time as day_time, timezone
from pathlib import Path
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.licensing import issue_license  # noqa: E402

def keygen(args):
    private_path = Path(args.private_key).expanduser()
    public_path = Path(args.public_key).expanduser()
    if private_path.resolve() == public_path.resolve():
        raise ValueError("Private and public key paths must be different.")
    for path in (private_path, public_path):
        path.parent.mkdir(parents=True, exist_ok=True)

    private = Ed25519PrivateKey.generate()
    private_bytes = private.private_bytes(
        serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
        serialization.NoEncryption())
    public_bytes = private.public_key().public_bytes(
        serialization.Encoding.PEM, serialization.PublicFormat.SubjectPublicKeyInfo)

    # Exclusive creation prevents silently destroying a publisher's existing key.
    # Roll back only files created by this invocation if either write fails.
    private_created = public_created = False
    try:
        with private_path.open("xb") as stream:
            private_created = True
            stream.write(private_bytes)
        with public_path.open("xb") as stream:
            public_created = True
            stream.write(public_bytes)
    except BaseException:
        if public_created:
            public_path.unlink(missing_ok=True)
        if private_created:
            private_path.unlink(missing_ok=True)
        raise

    try:
        private_path.chmod(0o600)
    except OSError:
        pass
    print(f"Private signing key: {private_path} (keep offline; never commit)")
    print(f"Public verification key: {public_path}")

def issue(args):
    private = serialization.load_pem_private_key(Path(args.private_key).expanduser().read_bytes(), password=None)
    expiry = datetime.combine(date.fromisoformat(args.expires), day_time.max, tzinfo=timezone.utc).timestamp()
    payload = {"version": 1, "license_id": str(uuid.uuid4()), "customer": args.customer,
               "issued_at": int(time.time()), "expires_at": int(expiry),
               "features": [x.strip() for x in args.features.split(",") if x.strip()]}
    token = issue_license(payload, private); out = Path(args.output).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    created = False
    try:
        with out.open("x", encoding="utf-8") as stream:
            created = True
            stream.write(json.dumps(token, indent=2))
            stream.flush()
            os.fsync(stream.fileno())
    except BaseException:
        if created:
            out.unlink(missing_ok=True)
        raise
    print(f"Issued {payload['license_id']} for {args.customer}; expires {args.expires}; features {', '.join(payload['features'])}")
    print(f"Licence file: {out}")

def main():
    parser = argparse.ArgumentParser(description="Alignner offline licence administration")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("keygen"); p.add_argument("--private-key", required=True); p.add_argument("--public-key", required=True); p.set_defaults(func=keygen)
    p = sub.add_parser("issue"); p.add_argument("--private-key", required=True); p.add_argument("--customer", required=True)
    p.add_argument("--expires", required=True, help="YYYY-MM-DD UTC"); p.add_argument("--features", default="live_capture")
    p.add_argument("--output", required=True); p.set_defaults(func=issue)
    args = parser.parse_args(); args.func(args)

if __name__ == "__main__": main()

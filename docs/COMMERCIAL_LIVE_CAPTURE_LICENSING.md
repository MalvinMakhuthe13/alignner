# Commercial live-capture licensing

Alignner supports offline signed feature licences for commercial live capture. It uses
Ed25519 signatures: customers receive a JSON licence file, while the application contains
only the publisher's public key. Keep the private signing key outside the repository and
offline.

## Generate publisher keys

```bash
python tools/license_admin.py keygen --private-key ./private/alignner-license.pem --public-key ./public/alignner-license.pem
```

Configure the commercial build with `ALIGNNER_LICENSE_PUBLIC_KEY_FILE=/path/to/alignner-license-public.pem`
and `ALIGNNER_REQUIRE_LICENSE=1`. The public key can also be supplied as raw-key base64
through `ALIGNNER_LICENSE_PUBLIC_KEY`.

## Issue a customer licence

```bash
python tools/license_admin.py issue --private-key ./private/alignner-license.pem --customer "Customer Name" --expires 2027-12-31 --features live_capture --output customer-license.json
```

Send the JSON file to the customer. They activate it in the Live Capture tab. The default
feature is `live_capture`; comma-separated feature names can be issued as the product grows.

## Enforcement and limitations

Set `ALIGNNER_REQUIRE_LICENSE=1` in a commercial build. Without enforcement, local
development remains usable without a licence. Do not ship the private key. Verification
is offline and requires no FUMOCA account or licensing server.

This implementation enforces feature entitlement and expiry in the application UI
and again at the capture-server construction boundary, so direct Python callers cannot
start the phone capture service while a required licence is missing or invalid. It does
not yet provide online seat counting, device activation limits, subscriptions, payment
processing, or revocation of already-issued offline licences.

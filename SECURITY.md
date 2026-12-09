# Security policy

## Reporting

Report vulnerabilities privately to the project owner rather than in a
public issue. Include reproduction steps and the affected file; do not paste
credentials. Expected response: acknowledgement within a week for v0.1.

## NEVER commit

- API keys, tokens, passwords, session cookies;
- `.env` files, local configuration with credentials;
- private keys or certificate material;
- the private source corpus or unpublished run artifacts;
- local absolute paths identifying the author's account.

The published corpus digests are pinned in
`tests/test_session_action_runner.py` (`FROZEN_HASHES`); any byte change
fails the suite. Before publication, scan every corpus string for
key-shaped live secrets and for the original username. Verified
placeholders (`[SECRET]`, `***`, `[REDACTED]`, `[LONG_IDENTIFIER]`) are
allowed; a real key-shaped value must never be published.

## Rotation

If a live secret is found in any published file: treat it as compromised,
rotate it with the provider, replace the value with `<secret>`, regenerate
hashes and publish a new release. Never edit the value in place without
updating `hashes.sha256` and `DATA_PROVENANCE.md`.

## Supply chain

No Python dependencies are required; the harness pulls no images and
starts no services. See `THIRD_PARTY_NOTICES.md`.

Live keys and tokens belong only in local `.env` files or the token
file named by a run config's `provider_token_file`, never in reports
or bundles. No external memory service is integrated into the
harness; if one is added later, it must run as a separate process
with its own license recorded in `THIRD_PARTY_NOTICES.md`.

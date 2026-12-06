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

`tools/redact_corpus.py --check` validates the published corpus, confirms its
two hash lines, checks for the original username and scans every corpus string
for key-shaped live secrets. Verified placeholders (`[SECRET]`, `***`,
`[REDACTED]`, `[LONG_IDENTIFIER]`) are allowed; a real key-shaped value fails
the check. `--check` never edits the corpus.

## Rotation

If a live secret is found in any published file: treat it as compromised,
rotate it with the provider, replace the value with `<secret>`, regenerate
hashes and publish a new release. Never edit the value in place without
updating `hashes.sha256` and `DATA_PROVENANCE.md`.

## Supply chain

No Python dependencies are required; the Mem0 service image is pinned in
`lab/docker-compose.yml`; third-party service versions are recorded in run
manifests. See `THIRD_PARTY_NOTICES.md`.

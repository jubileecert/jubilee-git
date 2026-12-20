# Security Policy

## Scope of Guarantees
`jubilee-git` (`jbit`; legacy alias `jit`) provides mathematical exact unlearning (`Hot == Cold`, `DelSHA == 0`) over memory state stored inside a `.jit/` repository, permanent `Sticky C*` anti-resurrection guards, and offline-verifiable RFC 8032 Ed25519 deletion receipts.

It does **not** alter pretrained weights of external LLM providers, and cryptographic software receipts do not constitute legal advice.

## Key Material & Offline Default
- By default, `jubilee-git` makes **zero** outbound network requests.
- Private issuer keys are stored locally at `.jit/audit/keys/issuer_ed25519.key` (mode `0600` on POSIX). Never commit `.jit/audit/keys/` to a public repository.
- When optional external witnessing (`--witness-url`) is explicitly enabled, only cryptographic digests and counts are sent; plaintext memory text, item IDs, and source URIs are rejected by the witness serializer and never transmitted.

## Reporting a Vulnerability
Please report security issues privately by emailing `thaddeusholston@gmail.com` or opening a GitHub Security Advisory at `https://github.com/jubileecert/jubilee-git/security/advisories`.

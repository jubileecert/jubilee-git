# Changelog

All notable changes to `jubilee-git` (`jit`) are documented in this file.

## [0.1.0] - 2026-12-18

### Added
- **Two-World On-Disk Architecture (`.jit/audit/` vs `.jit/serve/`):** Strict separation between append-only audit logs, Ed25519 keys, Sticky `C*` tombstones, and pure deterministic serving projections (`Hot == Cold`, `DelSHA == 0` across all `k!` survivor insertion orders).
- **Full Developer CLI (`jit` / `jubilee-git`) & Python SDK (`JitRepo`):** `init`, `commit`, `query`, `forget --cascade`, `branch`, `checkout`, `status`, `log`, `verify`, `mcp`, and built-in `demo`, with `--json` output on every command.
- **Pure-Stdlib MCP Stdio Server (`jit mcp`):** Zero external MCP SDK dependencies; exposes 8 tools (`jit_remember`, `jit_add_rule`, `jit_query`, `jit_forget`, `jit_branch`, `jit_checkout`, `jit_status`, `jit_verify`) and 2 resources (`jit://rules/active`, `jit://status`).
- **Dual-Version `jubilee-ai` Compatibility:** Native fast path on `jubilee-ai >= 10.1.0` (`retrieve_dual_rrf`, epoch-cached BLAS dense, vectorized inverted BM25, `O(1)` `hot_excise`, streaming SHA-256) plus an exact order-invariant fallback path for `jubilee-ai == 10.0.0`.
- **Offline RFC 8032 Ed25519 Deletion Receipts & Optional Zero-Plaintext External Witnessing:** Standalone `jit verify --receipt <path>` plus optional Anchor v4 `--witness-url` counter-signing transmitting cryptographic root commitments only.

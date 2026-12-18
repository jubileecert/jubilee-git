# Changelog

All notable changes to `jubilee-git` (`jit`) are documented in this file.

## [0.2.0] - 2026-12-18

### Added
- **SPLICE × PORTICO Dual-Tree Merkle Proofs in Deletion Receipts (`jubilee.git.deletion_receipt.v2`):** When running on `jubilee-ai >= 10.2.0`, `JitRepo.forget(...)` computes canonical MSB-first compressed 256-bit SPLICE live and dead (Sticky `C*` tombstone) Merkle trees and embeds compact `~1.1 KiB` Ed25519-signed dual-tree transition proofs (`splice_merkle_proof`) for every excised item (including multi-node cascade chains) under domain tag `JUBILEE-GIT-DELETION-RECEIPT-V2\x00`.
- **Offline Dual-Tree Verification & CLI Reporting:** `verify_deletion_receipt`, `verify_receipt_offline`, `JitRepo.verify`, and `jit verify --receipt <path>` cryptographically verify every SPLICE live-absence and reverse dead-tombstone transition offline and report `splice_merkle_verified: true` and `proof_bytes`.
- **100% Backward Compatibility:** Continues verifying legacy `jubilee.git.deletion_receipt.v1` receipts seamlessly and gracefully falls back to `v1` receipts when running on `jubilee-ai < 10.2.0` (without `jubilee_ai.splice_radix`).

## [0.1.0] - 2026-12-18

### Added
- **Two-World On-Disk Architecture (`.jit/audit/` vs `.jit/serve/`):** Strict separation between append-only audit logs, Ed25519 keys, Sticky `C*` tombstones, and pure deterministic serving projections (`Hot == Cold`, `DelSHA == 0` across all `k!` survivor insertion orders).
- **Full Developer CLI (`jit` / `jubilee-git`) & Python SDK (`JitRepo`):** `init`, `commit`, `query`, `forget --cascade`, `branch`, `checkout`, `status`, `log`, `verify`, `mcp`, and built-in `demo`, with `--json` output on every command.
- **Pure-Stdlib MCP Stdio Server (`jit mcp`):** Zero external MCP SDK dependencies; exposes 8 tools (`jit_remember`, `jit_add_rule`, `jit_query`, `jit_forget`, `jit_branch`, `jit_checkout`, `jit_status`, `jit_verify`) and 2 resources (`jit://rules/active`, `jit://status`).
- **Dual-Version `jubilee-ai` Compatibility:** Native fast path on `jubilee-ai >= 10.1.0` (`retrieve_dual_rrf`, epoch-cached BLAS dense, vectorized inverted BM25, `O(1)` `hot_excise`, streaming SHA-256) plus an exact order-invariant fallback path for `jubilee-ai == 10.0.0`.
- **Offline RFC 8032 Ed25519 Deletion Receipts & Optional Zero-Plaintext External Witnessing:** Standalone `jit verify --receipt <path>` plus optional Anchor v4 `--witness-url` counter-signing transmitting cryptographic root commitments only.

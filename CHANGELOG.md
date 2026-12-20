# Changelog

All notable changes to `jubilee-git` (`jbit`; legacy alias `jit`) are documented in this file.

## [0.3.3] - 2026-12-20

### Fixed
- **Persisted Repository `embedding_dim` (`JitRepo.init(..., embedding_dim=N)`):** Persisted the configured default `embedding_dim` in `.jit/serve/config.json` and propagated it into initial `write_branch_serve`, WAL `BRANCH_CREATE`, empty-dense reset (`Hot == Cold`), `branch_create`, `load_branch_memory`, and `verify()` (falling back to `DEFAULT_EMBEDDING_DIM` for legacy pre-v0.3.3 repositories).
- **Crash-Safe `branch_create` Ordering:** `tombstones.inherit_branch(...)` and `tombstones.save(...)` now execute strictly BEFORE `write_branch_serve(...)` so a mid-fork crash can never create a tombstone-free branch file that resurrects forgotten secrets.
- **Zero Ghost In-Memory RAM State on Persistence Errors:** All mutating methods (`commit`, `forget`, `forget_batch`, `forget(..., all_branches=True)`, `branch_create`) evict cached branch runtimes on any mutation or persistence error so failed writes never serve ghost state or leak on subsequent commits.
- **Closed `verify()` WAL vs. Tombstones & Archived Receipts Wipe Bypasses:** `JitRepo.verify()` now cross-checks every WAL `FORGET` (plus forked `BRANCH_CREATE` inheritance) against `tombstones.json` and every WAL `RECEIPT_ISSUED` against archived `.jit/audit/receipts/*.json` (existence, cryptographic verification, ID/branch binding, and SHA-256 hash), failing closed cleanly on wiped/truncated tombstones or deleted/swapped archived receipts.
- **100% Browser WASM Gate 4 `reason` Parity:** Rejected ASCII control characters (`0x00–0x1F`, e.g., `\n`, `\r`, `\t`, `\x00`) in `reason` on both receipt creation (`forget`, `forget_batch`, `sign_deletion_receipt`) and receipt verification (`verify_deletion_receipt`).
- **POSIX Key-File Persistence Safety:** Fixed a POSIX double-close `fd` hazard in `crypto._write_key_file` and added `_fsync_dir_posix(path.parent)` after atomic `os.replace`.
- **Packaging, License Notice & Documentation Sync:** Added Apache-2.0 `NOTICE` (included in `pyproject.toml` `license-files`), bumped dependency to `jubilee-ai>=10.3.3`, synced rebuilt `jubilee_splice.wasm` metrics (`9,992` bytes / `9.76 KiB`, `0` imports, `0` floats), and updated README `--witness-url` example to self-hosted placeholder `https://witness.example.com/api/v4/anchor`.

## [0.3.2] - 2026-12-20

### Fixed
- **CLI `--cascade` Flag Support:** Registered `--cascade` (mutually exclusive with `--no-cascade`, default `True`) on `jbit forget` and `jbit forget-batch` so documented commands like `jbit forget <id> --cascade` succeed cleanly.
- **`jbit init` Environment Variable Resolution:** Stopped hardcoding `".jit"` when neither `--dir` nor `--repo` is provided, so `jbit init` respects `$JBIT_DIR` / `$JBIT_REPO` / `$JIT_DIR` / `$JIT_REPO` (falling back to `./.jit`).
- **Receipt Forgery & `repo_id` Pinning:** `verify_deletion_receipt` / `verify_deletion_receipt_file` now unconditionally enforce `receipt["repo_id"] == derive_repo_id(pub32)` even in standalone offline mode; `JitRepo.verify(receipt_path=...)` pins `expected_public_key=self.issuer_public_key_hex`, checks `repo_id` and `branch`, and always verifies archived receipts in `.jit/audit/receipts/`.
- **Honest Ed25519 Cold-Verification Attestation:** Passing `verify_cold=False` to `forget` / `forget_batch` now honestly signs `hot_eq_cold_verified=False` and `del_sha_zero=False` in both the signed receipt and `ForgetResult` (never attesting unverified `Hot == Cold`).
- **`Hot == Cold` `embedding_dim` Leak Eliminated:** Once zero dense vectors remain on a branch, `embedding_dim` resets canonically to `DEFAULT_EMBEDDING_DIM` so inserting and forgetting a dense vector of any dimension yields byte-identical `branches/<branch>.json` and `serve_digest` vs. a fresh cold rebuild.
- **Crash-Safe Atomic Persistence, Locking & `--all-branches` Hardening:** Validated `--witness-url` before mutating repository state; added cross-process advisory locking (`.jit/audit/.lock` via stdlib `msvcrt`/`fcntl`), atomic WAL writes (`temp -> flush -> fsync -> os.replace`), and fail-closed torn trailing WAL line detection; fixed `--all-branches` so sibling branches are never bricked by unrelated descendant IDs and alias plaintext copies are excised cleanly; hoisted provenance DAG adjacency construction in `forget_batch` to `O(N + E)`.
- **MCP JSON `null` Handling & Version Hygiene:** Fixed `mcp_server.py` optional string/list/int/bool argument validation so explicit JSON `null` no longer coerces into `"None"`, synced `SERVER_VERSION` and witness `User-Agent` to `0.3.2`, and clarified raw `NativeSpliceTree.delete_batch` vs. full `JitRepo.forget_batch()` benchmark scope in `README.md`.

## [0.3.1] - 2026-12-20

### Changed
- **Primary CLI Renamed from `jit` to `jbit`:** Avoids ambiguity with Just-In-Time compilation (`torch.jit` / `jax.jit` / `@triton.jit`). The primary console entrypoint is now `jbit` (`jbit init`, `jbit commit`, `jbit query`, `jbit forget`, `jbit forget-batch`, `jbit verify`, `jbit mcp`, `jbit demo`), with `prog="jbit"` and `$JBIT_DIR` / `$JBIT_REPO` environment support.
- **100% Backwards-Compatible Legacy Aliases Preserved:** Both `jit` and `jubilee-git` console scripts remain installed in `[project.scripts]` pointing identically to `jubilee_git.cli:main`, `$JIT_DIR` / `$JIT_REPO` and `.jit/` repository layouts remain supported, and all existing MCP tool names (`jit_*`) and resource URIs (`jit://*`) remain unchanged so no existing agent scripts or configs break.

## [0.3.0] - 2026-12-18

### Added
- **Freestanding C99 `NativeSpliceTree` Acceleration (`c99_native`):** Automatically compiles and binds `jubilee_ai`'s headerless freestanding C99 SPLICE Merkle radix engine (with 100% wire-byte-identical automatic pure-Python fallback when no C99 compiler is present), delivering microsecond `O(log N)` proof generation and offline verification (`build_dual_tree_deletion_proof_native`, `verify_dual_tree_deletion_proof_native`).
- **Persistent Incremental Per-Branch SPLICE Trees:** `_BranchRuntime` lazily caches live and dead `NativeSpliceTree` handles per branch and updates them incrementally in `O(log N)` on `commit` and `forget` with `Hot == Cold` verification.
- **Atomic GDPR Batch Unlearning (`JitRepo.forget_batch` & `jit forget-batch`):** Supports both full per-item `v2` SPLICE dual-tree proof envelopes and bulk C99 `NativeSpliceTree.delete_batch` mode (`--no-per-item-proofs`) for sub-second `200,000`-record local GDPR batch deletion.
- **Backend Visibility:** `native_splice_available()`, `splice_backend_info()`, `jit status`, and `jit verify` now report the active `splice_backend` (`c99_native`, `python_fallback`, or `unavailable`).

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

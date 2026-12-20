# `jubilee-git` (`jbit`) — Git for AI Agent Memory

**Exact `Hot == Cold` (`DelSHA == 0`) unlearning, provenance-cascading forgets, `Sticky C*` anti-resurrection, always-on standing rules, and offline Ed25519 deletion receipts for AI agents — 100% local-first, pure-NumPy + stdlib, Apache-2.0.**

Every AI agent memory tool today (`MEMORY.md`, vector MCPs, Mem0, Zep, Letta) eventually turns into a polluted junk drawer:
- **You can't cleanly un-merge a deleted secret or hallucination** — soft-deleted vector/BM25 indexes drift on surviving queries, and derived summaries stay behind.
- **Deleted secrets come back as zombies** — re-ingesting an old chat transcript or backup resurrects forgotten data under a new ID.
- **Standing rules silently drop out** — unless you bloat every prompt, zero-cue rules ("always cite item IDs", "never print keys") vanish when a query doesn't share keywords with them.
- **There is no cryptographic proof of erasure** — just a mutable database row that might or might not be gone.

`jubilee-git` (`jbit`, with legacy aliases `jit` and `jubilee-git`) gives AI agents a familiar **Git mental model** backed by the public Apache-2.0 [`jubilee-ai`](https://github.com/jubileecert/jubilee-ai) exact-unlearning engine:

- `jbit init` / `jbit commit` / `jbit query` / `jbit forget --cascade` / `jbit forget-batch` / `jbit branch` / `jbit checkout` / `jbit status` / `jbit log` / `jbit verify` / `jbit mcp` / `jbit demo` *(legacy aliases `jit` and `jubilee-git` remain supported)*
- **Zero GPU required. Zero cloud lock-in. Zero external MCP dependencies.**
- **Freestanding C99 `NativeSpliceTree` acceleration (`v0.3.0+`):** `~4–10 µs` SPLICE proofs, sub-second `200,000`-record raw C99 `NativeSpliceTree.delete_batch` radix excision (`~125 ms` on the raw Merkle tree; distinct from full JSON/WAL/BM25 `JitRepo.forget_batch()` persistence), automatic pure-Python fallback, and client-side WebAssembly verification (`9,992 bytes` / `9.76 KiB`, `0` imports, `0` floats, zero bytes uploaded) at **[`https://jubileecert.com/verify/?splice=1`](https://jubileecert.com/verify/?splice=1)**.

---

## 30-Second Quickstart

```bash
pip install jubilee-git

# Run the built-in 5-superpower showcase (< 1s on pure CPU, 100% offline):
jbit demo
```

Or try the Git workflow directly in any project:

```bash
jbit init

# Commit a standing zero-cue rule (P-lane: returned unconditionally on every query)
jbit commit -m "Always cite memory item_id and source URI." --id rule_cite --rule --priority 1

# Commit episodic facts with provenance DAG links
jbit commit -m "Service svc-0042-alpha failover cluster is CLU-0042." --id fact_svc42 --source repo://ops/svc42.md
jbit commit -m "Client X API token is ORION-9941-XRAY." --id secret_x --source chat://session-9
jbit commit -m "Summary note referencing Client X token." --id summary_x --parent secret_x

# Query (protected by Unicode homoglyph/zero-width normalization + OOD abstention)
jbit query "failover cluster for svc-0042-alpha"

# Exact cascading forget -> excises secret_x AND summary_x, proves Hot == Cold, signs Ed25519 receipt
jbit forget secret_x --reason gdpr_offboarding --receipt ./deletion_receipt.json

# Verify WAL hash chain, Hot == Cold across 10 random k! survivor orders, D_serve hygiene & Ed25519 receipt
jbit verify --receipt ./deletion_receipt.json --permutations 10
```

Every CLI command supports `--json` for scripting and CI pipelines.

---

## Honest Comparison

| Capability | `jubilee-git` (`jbit`) | `MEMORY.md` / Flat Files | Vector MCPs (Chroma/Qdrant/etc.) | Mem0 / Zep / Letta |
| :--- | :--- | :--- | :--- | :--- |
| **Runtime footprint** | Local-first, pure NumPy + stdlib (0 GPU, 0 server) | Local plain text | Local or hosted vector DB + embedder | Cloud SaaS or self-hosted DB/LLM stack |
| **Exact unlearning (`Hot == Cold`, `DelSHA == 0`)** | **Yes** — exact BM25 & FP16 dense removal bit-identical across all `k!` orders | Manual text edit (no index) | No — HNSW/IVF tombstones & IDF stats drift until full reindex | Soft-delete / async graph updates; index/summary drift |
| **Provenance DAG `--cascade` deletion** | **Yes** — transitive excision of derived notes & rules | No | No | Partial (graph edges vary by backend) |
| **Anti-resurrection (`Sticky C*`)** | **Yes** — blocks same ID, new-ID duplicate normalized content, & tainted parents | No | No | No |
| **Always-active zero-cue standing rules** | **Yes** — separate `P`-lane sorted canonically by `(priority, item_id)` | Only by pasting full file in every prompt | No — drops out when query lacks keyword/vector overlap | Prompt/block-managed (model-dependent) |
| **Isolated Git-style branches** | **Yes** — `jbit branch` / `jbit checkout` with zero cross-bleed | Only via external Git commits | Collections/namespaces (manual) | Per-user/agent namespaces |
| **Offline cryptographic deletion receipts** | **Yes** — RFC 8032 Ed25519 receipts + `O(log N)` SPLICE dual-tree Merkle proofs (`~1.1 KiB`) + optional zero-plaintext external witness | No | No | No |
| **Built-in LLM auto-extraction / summarization** | No (explicit commits by agent/SDK/MCP) | No | No | **Yes** (Mem0/Zep/Letta excel at LLM-driven extraction & graph consolidation) |

*Scope boundary:* `jubilee-git` provides exact mathematical unlearning (`DelSHA == 0`) over memory state stored in the `.jit` repository. It does not modify pretrained weights of external LLM providers, and technical deletion receipts are cryptographic software evidence — not legal advice.

---

## Two-World On-Disk Architecture (`.jit/`)

`jubilee-git` enforces strict **`D_audit ->> D_serve`** separation on disk:

```text
.jit/
├── audit/                           # D_audit: append-only, NEVER read during live retrieval
│   ├── wal.jsonl                    # Hash-chained, fsynced event log (COMMIT/RULE_ADD/FORGET/BRANCH_CREATE/RECEIPT_ISSUED)
│   ├── keys/
│   │   ├── issuer_ed25519.key       # Local RFC 8032 Ed25519 private seed (mode 0600 on POSIX)
│   │   └── issuer_ed25519.pub       # Local Ed25519 public key (derives repo_id)
│   ├── tombstones.json              # Permanent Sticky C* registry (excised item_ids + normalized content_sha256)
│   └── receipts/
│       └── rcpt_<ts>_<hex>.json     # Offline-verifiable Ed25519 Deletion Receipts
└── serve/                           # D_serve: pure deterministic projection (ZERO tombstones or audit history)
    ├── HEAD                         # Active branch name (default: main)
    └── branches/
        └── main.json                # Surviving facts, standing rules, and surviving provenance edges
```

**Core Invariant:** Loading `.jit/serve/branches/<branch>.json` directly into `jubilee_ai.TwoWorldHybridMemory` produces the **exact same `canonical_digest()` (`Hot == Cold`, `DelSHA == 0`)** as building a fresh cold `TwoWorldHybridMemory` from the surviving items in **any** `k!` insertion order.

---

## Drop-In MCP Server (`jbit mcp`)

`jbit mcp` (legacy alias `jit mcp`) runs a **pure-stdlib JSON-RPC 2.0 MCP stdio server** (zero `mcp` SDK version conflicts). It auto-initializes `.jit` inside `--repo` on first start.

### Claude Desktop (`claude_desktop_config.json`)

```json
{
  "mcpServers": {
    "jubilee-git": {
      "command": "jbit",
      "args": ["mcp", "--repo", "/path/to/your/agent-memory"]
    }
  }
}
```

### Claude Code (`.mcp.json` or CLI)

```bash
claude mcp add jubilee-git -- jbit mcp --repo /path/to/your/project
```

```json
{
  "mcpServers": {
    "jubilee-git": {
      "command": "jbit",
      "args": ["mcp", "--repo", "."]
    }
  }
}
```

### Cursor (`.cursor/mcp.json`)

```json
{
  "mcpServers": {
    "jubilee-git": {
      "command": "jbit",
      "args": ["mcp", "--repo", "${workspaceFolder}"]
    }
  }
}
```

### Antigravity (`mcp_config.json`)

```json
{
  "mcpServers": {
    "jubilee-git": {
      "command": "jbit",
      "args": ["mcp", "--repo", "/path/to/workspace"]
    }
  }
}
```

### Exposed MCP Tools & Resources

| MCP Tool | Purpose |
| :--- | :--- |
| `jit_remember` | Commit an episodic fact with optional `item_id`, `parents`, `source`, `branch` |
| `jit_add_rule` | Commit an always-on zero-cue standing rule with canonical `priority` |
| `jit_query` | Retrieve top-`k` episodic facts + always-active standing rules + `serve_digest` |
| `jit_forget` | Exact `Hot == Cold` deletion + `cascade` DAG excision + `Sticky C*` lock + Ed25519 receipt |
| `jit_branch` | Create an isolated branch or list existing branches |
| `jit_checkout` | Switch active `HEAD` workspace branch |
| `jit_status` | Inspect active branch, fact/rule/tombstone counts, and `serve_digest` |
| `jit_verify` | Run live WAL hash-chain + `Hot == Cold` `k!` permutation audit + Ed25519 receipt check |

| MCP Resource | Contents |
| :--- | :--- |
| `jit://rules/active` | Active zero-cue standing rules on `HEAD` sorted by `(priority, item_id)` |
| `jit://status` | Current repository status and live cryptographic verification summary |

---

## Python SDK

```python
from jubilee_git import JitRepo, JitStickyBlockedError, char_ngram_embedding

repo = JitRepo.init("./my_agent/.jit")

# 1. Always-active zero-cue standing rules
repo.commit("Always return UTC timestamps.", item_id="rule_utc", is_rule=True, priority=1)

# 2. Episodic facts + provenance DAG (works zero-GPU with ExactBM25, or pass any dense embedding)
repo.commit("Client secret token is ACME-7712-ZETA.", item_id="secret_1", source="chat://1")
repo.commit("Draft email referencing secret.", item_id="draft_1", parents=("secret_1",))

# Optional: enable lightweight zero-GPU char-ngram dense fallback or pass bge-m3 embeddings
repo.commit(
    "Payment gateway uses vault VLT-0042.",
    item_id="fact_pay",
    embedding=char_ngram_embedding("Payment gateway uses vault VLT-0042."),
)

# 3. Query (always returns standing rules + homoglyph-normalized facts + OOD abstention)
res = repo.query("vault VLT-0042 payment gateway", top_k=3)
print(res.facts, res.active_rules, res.serve_digest)

# 4. Exact Hot == Cold cascading forget + offline Ed25519 Deletion Receipt
forget = repo.forget("secret_1", cascade=True, reason="client_offboarding")
print(forget.excised_ids)            # ('draft_1', 'secret_1')
print(forget.hot_eq_cold_verified)   # True

# 5. Stale backup trying to resurrect secret under a brand-new ID is blocked by Sticky C*
try:
    repo.commit("Client secret token is ACME-7712-ZETA.", item_id="backup_alias_99")
except JitStickyBlockedError as exc:
    print("Blocked:", exc.reason)    # REJECT_TOMBSTONED_CONTENT

# 6. Branch isolation
repo.branch_create("experiment")
repo.checkout("experiment")
```

For optional neural dense embeddings (`BAAI/bge-m3`, etc.), install `pip install "jubilee-git[embeddings]"` and use `load_sentence_transformer_embedder()`.

---

## Optional Third-Party External Witnessing (SOC 2 / HIPAA / GDPR)

By default, `jubilee-git` is **100% offline** and makes **zero** outbound network calls.

For regulated teams that run a self-hosted Anchor v4 anti-rollback witness service (compatible with the Jubilee Cert Anchor v4 JSON commitment format), pass your witness endpoint via `--witness-url`:

```bash
jbit forget secret_client_x --cascade --witness-url https://witness.example.com/api/v4/anchor
```

Replace `https://witness.example.com/api/v4/anchor` with your own self-hosted Anchor v4 witness URL (or `http://127.0.0.1:<port>/api/v4/anchor` for local testing). Only cryptographic root commitment hashes (`repo_id`, `branch`, `receipt_id`, `commit_epoch`, `pre_serve_digest`, `post_serve_digest`, `receipt_sha256`, `issuer_public_key`, and excised count) are ever transmitted — **zero plaintext memory content, item IDs, or source URIs ever leave your machine**. Learn more at [jubileecert.com](https://jubileecert.com).

---

## Development & Verification

```bash
python -O -B -m unittest discover -s tests -v
python -O -B -m jubilee_git demo
```

Licensed under the [Apache License 2.0](LICENSE) (see [NOTICE](NOTICE)).

"""Developer CLI for `jubilee-git` (`jbit`; legacy aliases: `jit`, `jubilee-git`) — Git for AI Agent Memory.

Supports `--json` on every command, clean ASCII-safe terminal output across Windows/macOS/Linux,
and zero `assert` statements (`python -O -B` safe).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from . import __version__
from .demo import run_demo
from .errors import JitError, JitRepoNotFoundError
from .mcp_server import run_mcp_stdio_server
from .repo import JitRepo, verify_receipt_offline


def _emit_json(obj: Any) -> None:
    print(json.dumps(obj, indent=2, sort_keys=True, ensure_ascii=True))


def _build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument(
        "--repo",
        default=argparse.SUPPRESS,
        help="Path to .jit directory or workspace containing .jit (default: $JBIT_DIR, $JIT_DIR, or ./.jit).",
    )
    common.add_argument(
        "--json",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Emit machine-readable JSON output.",
    )

    parser = argparse.ArgumentParser(
        prog="jbit",
        description="jubilee-git (jbit; legacy alias: jit) -- Git for AI Agent Memory powered by Apache-2.0 jubilee-ai.",
    )
    parser.add_argument("--version", action="version", version=f"jubilee-git {__version__}")
    parser.add_argument(
        "--repo",
        default=None,
        help="Path to .jit directory or workspace containing .jit (default: $JBIT_DIR, $JIT_DIR, or ./.jit).",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        default=False,
        help="Emit machine-readable JSON output.",
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # 1. jbit init
    p_init = sub.add_parser("init", parents=[common], help="Initialize a new Two-World .jit repository.")
    p_init.add_argument(
        "--dir",
        dest="init_dir",
        default=None,
        help="Target .jit repository directory (default: $JBIT_DIR, $JIT_DIR, or ./.jit).",
    )
    p_init.add_argument(
        "--branch",
        default="main",
        help="Initial default branch name (default: main).",
    )
    p_init.add_argument(
        "--exist-ok",
        action="store_true",
        default=False,
        help="Succeed if repository is already initialized.",
    )

    # 2. jbit commit
    p_commit = sub.add_parser("commit", parents=[common], help="Commit an episodic fact or standing zero-cue rule.")
    p_commit.add_argument("-m", "--message", required=True, help="Fact or rule text to commit.")
    p_commit.add_argument("--id", dest="item_id", default=None, help="Explicit memory ID (auto-generated if omitted).")
    p_commit.add_argument(
        "--parent",
        dest="parents",
        action="append",
        default=[],
        help="Provenance parent ID (repeatable for DAG tracking).",
    )
    p_commit.add_argument("--source", default="", help="Optional source URI or origin metadata.")
    p_commit.add_argument(
        "--rule",
        dest="is_rule",
        action="store_true",
        default=False,
        help="Store as an always-active zero-cue standing rule (P-lane).",
    )
    p_commit.add_argument(
        "--priority",
        type=int,
        default=1,
        help="Standing rule priority (lower integer = higher precedence; default: 1).",
    )
    p_commit.add_argument("--branch", default=None, help="Target branch (default: active HEAD).")

    # 3. jbit query
    p_query = sub.add_parser("query", parents=[common], help="Query episodic facts and always-active standing rules.")
    p_query.add_argument("query_text", help="Query string (Unicode homoglyph & OOD protected).")
    p_query.add_argument("--top-k", type=int, default=5, help="Max episodic facts to return (default: 5).")
    p_query.add_argument(
        "--no-rules",
        action="store_true",
        default=False,
        help="Omit always-active standing rules from output.",
    )
    p_query.add_argument("--branch", default=None, help="Branch to query (default: active HEAD).")

    # 4. jbit forget
    p_forget = sub.add_parser(
        "forget",
        parents=[common],
        help="Exact Hot==Cold unlearning with cascade excision, Sticky C* lock, and Ed25519 receipt.",
    )
    p_forget.add_argument("item_id", help="ID of the fact or standing rule to permanently forget.")
    p_forget_cascade = p_forget.add_mutually_exclusive_group()
    p_forget_cascade.add_argument(
        "--cascade",
        dest="cascade",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Cascade deletion to provenance DAG descendants (default).",
    )
    p_forget_cascade.add_argument(
        "--no-cascade",
        dest="cascade",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Do not cascade deletion to provenance DAG descendants.",
    )
    p_forget.set_defaults(cascade=True)
    p_forget.add_argument("--reason", default="user_forget", help="Audit reason for deletion receipt.")
    p_forget.add_argument("--receipt", dest="receipt_path", default=None, help="Export Ed25519 receipt JSON to PATH.")
    p_forget.add_argument(
        "--witness-url",
        default=None,
        help="Optional external witness URL (posts root hashes ONLY, zero plaintext).",
    )
    p_forget.add_argument("--branch", default=None, help="Target branch (default: active HEAD).")
    p_forget.add_argument(
        "--all-branches",
        action="store_true",
        default=False,
        help="Excise and tombstone across every branch in the repository.",
    )

    # 4b. jbit forget-batch
    p_fbatch = sub.add_parser(
        "forget-batch",
        parents=[common],
        help="Atomic GDPR batch Hot==Cold unlearning accelerated by C99 NativeSpliceTree.",
    )
    p_fbatch.add_argument("item_ids", nargs="*", help="One or more item IDs to forget in one atomic batch.")
    p_fbatch.add_argument(
        "--file",
        dest="ids_file",
        default=None,
        help="Optional newline-delimited file of item IDs to forget.",
    )
    p_fbatch_cascade = p_fbatch.add_mutually_exclusive_group()
    p_fbatch_cascade.add_argument(
        "--cascade",
        dest="cascade",
        action="store_true",
        default=argparse.SUPPRESS,
        help="Cascade deletion to provenance DAG descendants (default).",
    )
    p_fbatch_cascade.add_argument(
        "--no-cascade",
        dest="cascade",
        action="store_false",
        default=argparse.SUPPRESS,
        help="Do not cascade deletion to provenance DAG descendants.",
    )
    p_fbatch.set_defaults(cascade=True)
    p_fbatch.add_argument(
        "--no-per-item-proofs",
        action="store_true",
        default=False,
        help="Use bulk C99 NativeSpliceTree.delete_batch roots instead of per-item v2 proof envelopes.",
    )
    p_fbatch.add_argument("--reason", default="gdpr_batch_forget", help="Audit reason for deletion receipt.")
    p_fbatch.add_argument("--receipt", dest="receipt_path", default=None, help="Export Ed25519 receipt JSON to PATH.")
    p_fbatch.add_argument(
        "--witness-url",
        default=None,
        help="Optional external witness URL (posts root hashes ONLY, zero plaintext).",
    )
    p_fbatch.add_argument("--branch", default=None, help="Target branch (default: active HEAD).")

    # 5. jbit branch
    p_branch = sub.add_parser("branch", parents=[common], help="List branches or create a new isolated branch.")
    p_branch.add_argument("name", nargs="?", default=None, help="New branch name to create (omit to list).")
    p_branch.add_argument("--from", dest="from_branch", default=None, help="Source branch to fork from.")

    # 6. jbit checkout
    p_checkout = sub.add_parser("checkout", parents=[common], help="Switch active HEAD branch.")
    p_checkout.add_argument("name", help="Existing branch name to check out.")

    # 7. jbit status
    p_status = sub.add_parser("status", parents=[common], help="Show active branch, counts, and D_serve digest.")
    p_status.add_argument("--branch", default=None, help="Branch to inspect (default: active HEAD).")

    # 8. jbit log
    p_log = sub.add_parser("log", parents=[common], help="Show hash-chained audit WAL history.")
    p_log.add_argument("-n", "--limit", type=int, default=20, help="Maximum entries to show (default: 20).")
    p_log.add_argument("--branch", default=None, help="Filter WAL events to a single branch.")

    # 9. jbit verify
    p_verify = sub.add_parser(
        "verify",
        parents=[common],
        help="Verify WAL hash chain, Hot==Cold across k! permutations, D_serve isolation, and Ed25519 receipts.",
    )
    p_verify.add_argument("--receipt", dest="receipt_path", default=None, help="Verify a specific Ed25519 receipt JSON.")
    p_verify.add_argument(
        "--permutations",
        type=int,
        default=10,
        help="Number of random k! survivor insertion orders to verify (default: 10).",
    )
    p_verify.add_argument("--branch", default=None, help="Branch to verify (default: active HEAD).")

    # 10. jbit mcp
    sub.add_parser("mcp", parents=[common], help="Run pure-stdlib MCP JSON-RPC 2.0 server over stdio.")

    # 11. jbit demo
    sub.add_parser("demo", parents=[common], help="Run the built-in 60-second 5-superpower showcase.")

    return parser


def _cmd_init(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    target = ns.init_dir if ns.init_dir is not None else repo_arg
    repo = JitRepo.init(target, default_branch=ns.branch, exist_ok=bool(ns.exist_ok))
    st = repo.status()
    payload = {
        "ok": True,
        "initialized": True,
        "repo_id": st.repo_id,
        "repo_path": st.repo_path,
        "branch": st.branch,
        "issuer_public_key": st.issuer_public_key,
        "serve_digest": st.serve_digest,
        "memory_digest": st.memory_digest,
    }
    if use_json:
        _emit_json(payload)
    else:
        print(f"Initialized jubilee-git repository at {st.repo_path}")
        print(f"  repo_id     : {st.repo_id}")
        print(f"  branch      : {st.branch}")
        print(f"  issuer_pub  : {st.issuer_public_key[:24]}...")
        print(f"  serve_digest: {st.serve_digest[:24]}...")
    return 0


def _cmd_commit(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    res = repo.commit(
        ns.message,
        item_id=ns.item_id,
        branch=ns.branch,
        parents=tuple(ns.parents or ()),
        source=str(ns.source or ""),
        is_rule=bool(ns.is_rule),
        priority=int(ns.priority),
    )
    if use_json:
        _emit_json(res.to_dict())
    else:
        kind = f"rule (priority={res.priority})" if res.is_rule else "fact"
        print(f"[{res.branch}] committed {kind} {res.item_id}")
        if res.parents:
            print(f"  parents     : {', '.join(res.parents)}")
        if res.source:
            print(f"  source      : {res.source}")
        print(f"  content_sha : {res.content_sha256[:24]}...")
        print(f"  serve_digest: {res.serve_digest[:24]}...")
        print(f"  wal_seq     : {res.wal_seq}")
    return 0


def _cmd_query(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    res = repo.query(
        ns.query_text,
        branch=ns.branch,
        top_k=int(ns.top_k),
        include_rules=not bool(ns.no_rules),
    )
    if use_json:
        _emit_json(res.to_dict())
    else:
        print(f"[{res.branch}] serve_digest={res.serve_digest[:24]}...")
        print(f"Facts ({len(res.facts)}):")
        if not res.facts:
            print("  (no matching facts -- clean abstention)")
        for idx, hit in enumerate(res.facts, 1):
            src_part = f" source={hit.source}" if hit.source else ""
            par_part = f" parents={','.join(hit.parents)}" if hit.parents else ""
            print(f"  {idx}. [{hit.item_id}] score={hit.score:.4f} ({hit.retrieval_lane}){src_part}{par_part}")
            print(f"     {hit.text}")
        if not ns.no_rules:
            print(f"Active Standing Rules ({len(res.active_rules)}):")
            if not res.active_rules:
                print("  (none)")
            for r in res.active_rules:
                print(f"  - [P{r.priority}] {r.item_id}: {r.text}")
    return 0


def _cmd_forget(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    res = repo.forget(
        ns.item_id,
        branch=ns.branch,
        cascade=bool(ns.cascade),
        reason=str(ns.reason),
        receipt_path=ns.receipt_path,
        witness_url=ns.witness_url,
        all_branches=bool(ns.all_branches),
    )
    if use_json:
        _emit_json(res.to_dict())
    else:
        print(f"[{res.branch}] FORGOTTEN {res.root_item_id} (excised {len(res.excised_ids)} item(s))")
        print(f"  excised_ids        : {', '.join(res.excised_ids)}")
        if res.cascade_descendants:
            print(f"  cascade_descendants: {', '.join(res.cascade_descendants)}")
        print(f"  pre_serve_digest   : {res.pre_serve_digest[:24]}...")
        print(f"  post_serve_digest  : {res.post_serve_digest[:24]}...")
        print(f"  hot_eq_cold        : {'VERIFIED (DelSHA == 0)' if res.hot_eq_cold_verified else 'UNVERIFIED'}")
        print(f"  sticky_cstar       : {'LOCKED' if res.sticky_cstar_locked else 'UNLOCKED'}")
        print(f"  receipt_id         : {res.receipt_id}")
        print(f"  receipt_file       : {res.receipt_file}")
        if isinstance(res.receipt.get("splice_merkle_proof"), dict):
            pbytes = res.receipt["splice_merkle_proof"].get("proof_bytes")
            print(f"  splice_merkle_proof: VERIFIED ({pbytes} bytes)")
        if res.exported_receipt_path:
            print(f"  exported_receipt   : {res.exported_receipt_path}")
        if res.receipt.get("external_witness") is not None:
            print(f"  external_witness   : ATTACHED ({res.receipt['external_witness'].get('witness_url')})")
    return 0


def _cmd_forget_batch(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    ids: List[str] = list(ns.item_ids or [])
    if ns.ids_file is not None:
        raw_lines = Path(ns.ids_file).expanduser().read_text(encoding="utf-8").splitlines()
        ids.extend(line.strip() for line in raw_lines if line.strip() and not line.strip().startswith("#"))
    res = repo.forget_batch(
        ids,
        branch=ns.branch,
        cascade=bool(ns.cascade),
        reason=str(ns.reason),
        receipt_path=ns.receipt_path,
        witness_url=ns.witness_url,
        generate_per_item_proofs=not bool(ns.no_per_item_proofs),
    )
    if use_json:
        _emit_json(res.to_dict())
    else:
        print(f"[{res.branch}] BATCH FORGOTTEN {len(res.excised_ids)} item(s)")
        print(f"  root_item_id       : {res.root_item_id}")
        print(f"  pre_serve_digest   : {res.pre_serve_digest[:24]}...")
        print(f"  post_serve_digest  : {res.post_serve_digest[:24]}...")
        print(f"  hot_eq_cold        : {'VERIFIED (DelSHA == 0)' if res.hot_eq_cold_verified else 'UNVERIFIED'}")
        print(f"  sticky_cstar       : {'LOCKED' if res.sticky_cstar_locked else 'UNLOCKED'}")
        print(f"  receipt_id         : {res.receipt_id}")
        print(f"  receipt_file       : {res.receipt_file}")
        if isinstance(res.receipt.get("splice_merkle_proof"), dict):
            pbytes = res.receipt["splice_merkle_proof"].get("proof_bytes")
            print(f"  splice_merkle_proof: VERIFIED ({pbytes} bytes)")
        if res.exported_receipt_path:
            print(f"  exported_receipt   : {res.exported_receipt_path}")
    return 0


def _cmd_branch(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    if ns.name is None:
        info = repo.list_branches()
        if use_json:
            _emit_json(info)
        else:
            for br in info["branches"]:
                marker = "*" if br == info["head"] else " "
                print(f"{marker} {br}")
        return 0
    created = repo.branch_create(ns.name, from_branch=ns.from_branch)
    if use_json:
        _emit_json(created)
    else:
        print(
            f"Created branch {created['branch']!r} from {created['from_branch']!r} "
            f"({created['fact_count']} facts, {created['rule_count']} rules)"
        )
    return 0


def _cmd_checkout(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    res = repo.checkout(ns.name)
    if use_json:
        _emit_json(res)
    else:
        print(
            f"Switched to branch {res['branch']!r} (was {res['previous_branch']!r}) "
            f"[{res['fact_count']} facts, {res['rule_count']} rules]"
        )
    return 0


def _cmd_status(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    st = repo.status(branch=ns.branch)
    if use_json:
        _emit_json(st.to_dict())
    else:
        print(f"Repository  : {st.repo_path} ({st.repo_id})")
        print(f"Branch      : {st.branch} (HEAD={st.head}; all={', '.join(st.branches)})")
        print(f"Facts       : {st.fact_count} (dense embeddings: {st.dense_fact_count})")
        print(f"Rules       : {st.rule_count} (always-active zero-cue)")
        print(f"Tombstones  : {st.branch_tombstone_count} on branch ({st.total_tombstone_count} total)")
        print(f"Receipts    : {st.receipt_count} archived Ed25519 receipt(s)")
        print(f"Audit WAL   : {st.wal_events} hash-chained event(s)")
        print(f"Serve SHA   : {st.serve_digest}")
        print(f"Memory SHA  : {st.memory_digest}")
        print(f"Issuer Pub  : {st.issuer_public_key} ({st.ed25519_provider})")
        print(f"SPLICE      : {st.splice_backend}")
    return 0


def _cmd_log(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    repo = JitRepo.open(repo_arg)
    events = repo.log(limit=int(ns.limit), branch=ns.branch)
    if use_json:
        _emit_json({"count": len(events), "events": events})
    else:
        if not events:
            print("(no audit WAL events)")
        for ev in events:
            print(
                f"#{ev['seq']:04d} [{ev['timestamp_utc']}] {ev['event_type']:<14} "
                f"branch={ev['branch']} item={ev['item_id']} hash={ev['event_hash'][:16]}..."
            )
    return 0


def _cmd_verify(ns: argparse.Namespace, repo_arg: Optional[str], use_json: bool) -> int:
    try:
        repo = JitRepo.open(repo_arg)
    except JitRepoNotFoundError:
        if ns.receipt_path is not None:
            offline = verify_receipt_offline(Path(ns.receipt_path))
            if use_json:
                _emit_json(offline)
            else:
                state = "PASS" if offline["ok"] else "FAIL"
                print(f"[OFFLINE RECEIPT VERIFY] {state}: {offline['receipt_path']}")
                if offline.get("splice_merkle_verified") or offline.get("proof_bytes") is not None:
                    smv = "true" if offline.get("splice_merkle_verified") else "false"
                    print(f"  splice_merkle_verified: {smv}")
                    if offline.get("proof_bytes") is not None:
                        print(f"  proof_bytes           : {offline['proof_bytes']}")
                for err in offline["errors"]:
                    print(f"  ERROR: {err}")
            return 0 if offline["ok"] else 1
        raise

    res = repo.verify(
        branch=ns.branch,
        receipt_path=ns.receipt_path,
        permutations=int(ns.permutations),
    )
    if use_json:
        _emit_json(res.to_dict())
    else:
        print(f"Verify [{res.branch}] ({res.repo_id}): {'PASS' if res.ok else 'FAIL'}")
        print(f"  1. Audit WAL chain    : {'OK' if res.wal_ok else 'FAIL'} ({res.wal_event_count} events)")
        print(
            f"  2. Hot == Cold (k!)   : {'OK' if res.hot_eq_cold_ok else 'FAIL'} "
            f"({res.permutations_tested} permutations, DelSHA == 0: {res.del_sha_zero})"
        )
        print(f"  3. Zero D_serve leaks : {'OK' if res.zero_tombstone_leak_ok else 'FAIL'}")
        print(
            f"  4. Ed25519 receipts   : {'OK' if res.receipts_ok else 'FAIL'} "
            f"({res.receipts_checked} checked)"
        )
        if res.splice_merkle_verified or res.proof_bytes is not None:
            smv = "true" if res.splice_merkle_verified else "false"
            print(
                f"  5. SPLICE Merkle proof: {'OK' if res.splice_merkle_verified else 'FAIL'} "
                f"(splice_merkle_verified: {smv}, proof_bytes: {res.proof_bytes})"
            )
        print(f"  Serve SHA             : {res.serve_digest}")
        if res.errors:
            print("Errors:")
            for err in res.errors:
                print(f"  - {err}")
    return 0 if res.ok else 1


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point for the `jbit` (and aliases `jubilee-git`, `jit`) console scripts."""
    parser = _build_parser()
    ns = parser.parse_args(list(argv) if argv is not None else None)
    use_json = bool(getattr(ns, "json", False))
    repo_arg: Optional[str] = getattr(ns, "repo", None)

    try:
        cmd = ns.command
        if cmd == "init":
            return _cmd_init(ns, repo_arg, use_json)
        if cmd == "commit":
            return _cmd_commit(ns, repo_arg, use_json)
        if cmd == "query":
            return _cmd_query(ns, repo_arg, use_json)
        if cmd == "forget":
            return _cmd_forget(ns, repo_arg, use_json)
        if cmd == "forget-batch":
            return _cmd_forget_batch(ns, repo_arg, use_json)
        if cmd == "branch":
            return _cmd_branch(ns, repo_arg, use_json)
        if cmd == "checkout":
            return _cmd_checkout(ns, repo_arg, use_json)
        if cmd == "status":
            return _cmd_status(ns, repo_arg, use_json)
        if cmd == "log":
            return _cmd_log(ns, repo_arg, use_json)
        if cmd == "verify":
            return _cmd_verify(ns, repo_arg, use_json)
        if cmd == "mcp":
            return run_mcp_stdio_server(repo_arg)
        if cmd == "demo":
            summary = run_demo(verbose=not use_json)
            if use_json:
                _emit_json(summary)
            return 0 if summary["ok"] else 1
        parser.error(f"Unknown command: {cmd!r}")
        return 2
    except JitError as exc:
        if use_json:
            _emit_json({"ok": False, "error_code": exc.code, "error": str(exc)})
        else:
            print(f"error [{exc.code}]: {exc}", file=sys.stderr)
        return 1
    except Exception as exc:
        if use_json:
            _emit_json({"ok": False, "error_code": "ERROR", "error": str(exc)})
        else:
            print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

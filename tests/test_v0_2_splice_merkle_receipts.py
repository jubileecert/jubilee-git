"""Comprehensive v0.2.0 test suite for SPLICE x PORTICO dual-tree Merkle proofs in `jubilee-git`.

Verifies:
  1. Single-item, multi-node cascade (facts + derived rules), and `--no-cascade` forgets
     produce compact `jubilee.git.deletion_receipt.v2` receipts with verified dual-tree
     SPLICE live-absence + dead-tombstone Merkle proofs.
  2. Forged/tampered SPLICE Merkle proofs are rejected EVEN WHEN re-signed with the real
     issuer Ed25519 key (proving real cryptographic SPLICE verification, not just outer sig!).
  3. 100% backward compatibility verifying legacy `jubilee.git.deletion_receipt.v1` receipts.
  4. Graceful fallback to `v1` receipts when running against `jubilee-ai < 10.2.0` (without
     `jubilee_ai.splice_radix`), plus fail-closed rejection if verifying a `v2` receipt
     without `splice_radix`.
  5. `jbit verify --receipt <path>` CLI (both `--json` and human output, in-repo and standalone
     offline) reports `splice_merkle_verified: true` and `proof_bytes`.
  6. Compact proof byte budget (`< 1,400 B` per single-item deletion at `N = 200` items) and
     zero `assert` statements across all `jubilee_git` source files (`python -O -B` safe).
"""

from __future__ import annotations

import ast
import base64
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any, Dict, List, Tuple
from unittest import mock

import jubilee_git
from jubilee_git import (
    DELETION_RECEIPT_DOMAIN_TAG_V1,
    DELETION_RECEIPT_DOMAIN_TAG_V2,
    DELETION_RECEIPT_SCHEMA_V1,
    DELETION_RECEIPT_SCHEMA_V2,
    JitRepo,
    SPLICE_MERKLE_ALGORITHM,
    splice_radix_available,
    verify_deletion_receipt,
    verify_receipt_offline,
)
from jubilee_git import crypto as jit_crypto


def _subproc_env() -> Dict[str, str]:
    env = dict(os.environ)
    repo_root = Path(__file__).resolve().parent.parent
    paths = [str(repo_root / "src")]
    sibling_engine = repo_root.parent / "jubilee_v10_release_staging" / "src"
    if sibling_engine.is_dir():
        paths.append(str(sibling_engine))
    if env.get("PYTHONPATH"):
        paths.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(paths)
    env["PYTHONUTF8"] = "1"
    return env


def _run_jit(args: List[str], *, cwd: Path) -> Tuple[int, str, str]:
    proc = subprocess.run(
        [sys.executable, "-O", "-B", "-m", "jubilee_git", *args],
        cwd=str(cwd),
        env=_subproc_env(),
        capture_output=True,
        text=True,
        timeout=30,
    )
    return proc.returncode, proc.stdout, proc.stderr


class TestV02SpliceMerkleReceipts(unittest.TestCase):
    def test_01_v2_receipt_single_cascade_and_no_cascade_splice_proofs(self) -> None:
        self.assertEqual(jubilee_git.__version__, "0.3.3")
        self.assertTrue(splice_radix_available())

        with tempfile.TemporaryDirectory(prefix="jit_v02_splice_") as tmp:
            tmp_path = Path(tmp)
            repo = JitRepo.init(tmp_path / ".jit")

            # Build a corpus with facts, standing rules, and a provenance DAG
            for i in range(40):
                repo.commit(f"Enterprise fact {i} for cluster CLU-{i:04d}.", item_id=f"fact_{i:02d}")
            repo.commit("Always log UTC timestamps.", item_id="rule_base", is_rule=True, priority=1)
            repo.commit("Secret root payload SEC-4040-ALPHA.", item_id="sec_root")
            repo.commit("Child derived from secret.", item_id="sec_child", parents=("sec_root",))
            repo.commit(
                "Derived rule from secret.",
                item_id="sec_rule",
                parents=("sec_child",),
                is_rule=True,
                priority=2,
            )
            repo.commit("Independent parent fact.", item_id="nc_parent")
            repo.commit("Independent child surviving no-cascade.", item_id="nc_child", parents=("nc_parent",))

            # 1) Multi-node cascade forget (fact + derived fact + derived standing rule)
            rcpt_cascade = tmp_path / "cascade_v2.json"
            fres1 = repo.forget("sec_root", cascade=True, reason="gdpr_cascade_v2", receipt_path=rcpt_cascade)
            r1 = fres1.receipt

            self.assertEqual(r1["schema_version"], DELETION_RECEIPT_SCHEMA_V2)
            self.assertEqual(r1["domain_tag"], DELETION_RECEIPT_DOMAIN_TAG_V2)
            smp1 = r1["splice_merkle_proof"]
            self.assertEqual(smp1["algorithm"], SPLICE_MERKLE_ALGORITHM)
            self.assertEqual([s["item_id"] for s in smp1["steps"]], ["sec_child", "sec_root", "sec_rule"])
            self.assertEqual(smp1["proof_bytes"], sum(s["wire_bytes"] for s in smp1["steps"]))
            self.assertGreater(smp1["proof_bytes"], 500)
            self.assertNotEqual(smp1["pre_live_root"], smp1["post_live_root"])
            self.assertNotEqual(smp1["pre_dead_root"], smp1["post_dead_root"])

            ok1, errs1 = verify_deletion_receipt(r1, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(ok1, f"v2 cascade receipt verify failed: {errs1}")

            # 2) Single-item `--no-cascade` forget: surviving child's parents are stripped in D_serve,
            #    AND SPLICE live root must chain seamlessly from fres1's post_live_root!
            rcpt_nc = tmp_path / "nocascade_v2.json"
            fres2 = repo.forget("nc_parent", cascade=False, reason="single_nc_v2", receipt_path=rcpt_nc)
            r2 = fres2.receipt
            smp2 = r2["splice_merkle_proof"]
            self.assertEqual(smp2["pre_live_root"], smp1["post_live_root"])
            self.assertEqual(smp2["pre_dead_root"], smp1["post_dead_root"])
            self.assertEqual(len(smp2["steps"]), 1)
            self.assertLess(smp2["proof_bytes"], 1200)

            off2 = verify_receipt_offline(rcpt_nc, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(off2["ok"], f"offline verify failed: {off2['errors']}")
            self.assertTrue(off2["splice_merkle_verified"])
            self.assertEqual(off2["proof_bytes"], smp2["proof_bytes"])

            # In-repo verify checks all archived v2 receipts and reports splice_merkle_verified
            vres = repo.verify(permutations=5)
            self.assertTrue(vres.ok, f"repo.verify failed: {vres.errors}")
            self.assertTrue(vres.splice_merkle_verified)
            self.assertEqual(vres.proof_bytes, smp1["proof_bytes"] + smp2["proof_bytes"])

    def test_02_resigned_forged_splice_proof_rejected_fail_closed(self) -> None:
        """Even if a malicious issuer re-signs the outer receipt with the REAL Ed25519 key,
        any forged/tampered SPLICE dual-tree proof MUST be rejected by `verify_deletion_receipt`."""
        with tempfile.TemporaryDirectory(prefix="jit_v02_forged_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            for i in range(10):
                repo.commit(f"Record {i} with id REC-{i:04d}.", item_id=f"rec_{i:02d}")
            fres = repo.forget("rec_05", reason="forgery_test")
            seed32, pub32 = jit_crypto.load_ed25519_keypair(repo.paths.keys_dir)

            def _resign(mut_receipt: Dict[str, Any]) -> Dict[str, Any]:
                body = {k: mut_receipt[k] for k in jit_crypto._RECEIPT_V2_SIGNED_KEYS}
                msg = jit_crypto._receipt_signing_bytes(body, DELETION_RECEIPT_DOMAIN_TAG_V2)
                mut_receipt["signature_hex"] = jit_crypto.ed25519_sign(seed32, msg).hex()
                return mut_receipt

            # 1) Flip 1 bit inside the embedded binary SpliceDualTreeProof wire envelope and re-sign outer!
            c1 = copy.deepcopy(fres.receipt)
            raw_env = bytearray(base64.b64decode(c1["splice_merkle_proof"]["steps"][0]["envelope_b64"]))
            raw_env[len(raw_env) - 70] ^= 0x01  # flip 1 bit inside dead_proof Merkle sibling
            c1["splice_merkle_proof"]["steps"][0]["envelope_b64"] = base64.b64encode(bytes(raw_env)).decode("ascii")
            ok1, errs1 = verify_deletion_receipt(_resign(c1), expected_public_key=pub32.hex())
            self.assertFalse(ok1, "Forged re-signed SPLICE dead_proof bit-flip unexpectedly PASSED!")
            self.assertGreater(len(errs1), 0)

            # 2) Forge post_live_root mismatch and re-sign outer!
            c2 = copy.deepcopy(fres.receipt)
            old_hex = c2["splice_merkle_proof"]["post_live_root"]
            c2["splice_merkle_proof"]["post_live_root"] = ("1" if old_hex[0] == "0" else "0") + old_hex[1:]
            ok2, errs2 = verify_deletion_receipt(_resign(c2), expected_public_key=pub32.hex())
            self.assertFalse(ok2, "Forged re-signed post_live_root unexpectedly PASSED!")
            self.assertGreater(len(errs2), 0)

            # 3) Forge proof_bytes count mismatch and re-sign outer!
            c3 = copy.deepcopy(fres.receipt)
            c3["splice_merkle_proof"]["proof_bytes"] += 1
            ok3, errs3 = verify_deletion_receipt(_resign(c3), expected_public_key=pub32.hex())
            self.assertFalse(ok3, "Forged re-signed proof_bytes mismatch unexpectedly PASSED!")
            self.assertGreater(len(errs3), 0)

            # 4) Forge wrong config_digest / cross-branch replay and re-sign outer!
            c4 = copy.deepcopy(fres.receipt)
            c4["branch"] = "other-branch"
            ok4, errs4 = verify_deletion_receipt(_resign(c4), expected_public_key=pub32.hex())
            self.assertFalse(ok4, "Cross-branch re-signed SPLICE proof unexpectedly PASSED!")
            self.assertGreater(len(errs4), 0)

    def test_03_v1_backward_compat_and_jubilee_ai_10_1_graceful_fallback(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v02_compat_") as tmp:
            tmp_path = Path(tmp)
            repo = JitRepo.init(tmp_path / ".jit")
            repo.commit("Fact alpha A-1001", item_id="alpha")
            repo.commit("Fact beta B-2002", item_id="beta")
            repo.commit("Fact gamma G-3003", item_id="gamma")

            # First emit a v2 receipt under jubilee-ai >= 10.2.0
            rcpt_v2_path = tmp_path / "rcpt_v2.json"
            fres_v2 = repo.forget("alpha", reason="v2_forget", receipt_path=rcpt_v2_path)
            self.assertEqual(fres_v2.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V2)

            # Now simulate jubilee-ai 10.1.0 (without jubilee_ai.splice_radix)!
            rcpt_v1_path = tmp_path / "rcpt_v1.json"
            with mock.patch.object(jit_crypto, "_HAS_SPLICE_RADIX", False):
                self.assertFalse(splice_radix_available())
                fres_v1 = repo.forget("beta", reason="v1_fallback_forget", receipt_path=rcpt_v1_path)
                self.assertEqual(fres_v1.receipt["schema_version"], DELETION_RECEIPT_SCHEMA_V1)
                self.assertEqual(fres_v1.receipt["domain_tag"], DELETION_RECEIPT_DOMAIN_TAG_V1)
                self.assertNotIn("splice_merkle_proof", fres_v1.receipt)

                # v1 receipt verifies cleanly even without splice_radix
                ok_v1, errs_v1 = verify_deletion_receipt(
                    fres_v1.receipt, expected_public_key=repo.issuer_public_key_hex
                )
                self.assertTrue(ok_v1, f"v1 receipt failed verification on 10.1 fallback: {errs_v1}")

                # Trying to verify a v2 receipt when splice_radix is missing MUST fail closed!
                ok_v2_no_sr, errs_v2_no_sr = verify_deletion_receipt(fres_v2.receipt)
                self.assertFalse(ok_v2_no_sr)
                self.assertTrue(any("10.2.0" in e for e in errs_v2_no_sr))

            # Back on jubilee-ai >= 10.2.0: BOTH legacy v1 AND new v2 receipts verify cleanly!
            off_v1 = verify_receipt_offline(rcpt_v1_path, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(off_v1["ok"], f"Legacy v1 receipt failed on v0.2.0: {off_v1['errors']}")
            self.assertEqual(off_v1["schema_version"], DELETION_RECEIPT_SCHEMA_V1)
            self.assertFalse(off_v1["splice_merkle_verified"])
            self.assertNotIn("proof_bytes", off_v1)

            off_v2 = verify_receipt_offline(rcpt_v2_path, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(off_v2["ok"], f"v2 receipt failed on v0.2.0: {off_v2['errors']}")
            self.assertEqual(off_v2["schema_version"], DELETION_RECEIPT_SCHEMA_V2)
            self.assertTrue(off_v2["splice_merkle_verified"])
            self.assertGreater(off_v2["proof_bytes"], 0)

            # Repo containing mixed v1 + v2 archived receipts passes repo.verify() cleanly!
            vres_mixed = repo.verify(permutations=5)
            self.assertTrue(vres_mixed.ok, f"Mixed v1+v2 repo verify failed: {vres_mixed.errors}")
            self.assertEqual(vres_mixed.receipts_checked, 2)
            self.assertTrue(vres_mixed.splice_merkle_verified)

    def test_04_cli_verify_receipt_reports_splice_merkle_verified_and_proof_bytes(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v02_cli_") as tmp:
            work = Path(tmp)
            rc, out, err = _run_jit(["init", "--dir", str(work / ".jit"), "--json"], cwd=work)
            self.assertEqual(rc, 0, err)
            rc, out, err = _run_jit(
                ["commit", "-m", "Keep fact K-1001", "--id", "keep_1", "--json"], cwd=work
            )
            self.assertEqual(rc, 0, err)
            rc, out, err = _run_jit(
                ["commit", "-m", "Forget secret S-9999", "--id", "secret_1", "--json"], cwd=work
            )
            self.assertEqual(rc, 0, err)

            rcpt_path = work / "v2_cli_receipt.json"
            rc, out, err = _run_jit(
                ["forget", "secret_1", "--reason", "cli_v2_test", "--receipt", str(rcpt_path), "--json"],
                cwd=work,
            )
            self.assertEqual(rc, 0, f"forget failed: {err}\n{out}")
            f_data = json.loads(out)
            expected_bytes = f_data["receipt"]["splice_merkle_proof"]["proof_bytes"]
            self.assertGreater(expected_bytes, 300)
            self.assertLess(expected_bytes, 1400)

            # 1) In-repo `jbit verify --receipt <path> --json`
            rc, out, err = _run_jit(["verify", "--receipt", str(rcpt_path), "--json"], cwd=work)
            self.assertEqual(rc, 0, f"in-repo verify --json failed: {err}\n{out}")
            v_json = json.loads(out)
            self.assertTrue(v_json["ok"])
            self.assertTrue(v_json["splice_merkle_verified"])
            self.assertEqual(v_json["proof_bytes"], expected_bytes)

            # 2) In-repo human-readable `jbit verify --receipt <path>`
            rc, out, err = _run_jit(["verify", "--receipt", str(rcpt_path)], cwd=work)
            self.assertEqual(rc, 0, f"in-repo verify failed: {err}\n{out}")
            self.assertIn("splice_merkle_verified: true", out)
            self.assertIn(f"proof_bytes: {expected_bytes}", out)

            # 3) Standalone offline `jbit verify --receipt <path> --json` (NO `.jit` directory!)
            offline_dir = work / "offline_auditor"
            offline_dir.mkdir()
            rc, out, err = _run_jit(["verify", "--receipt", str(rcpt_path), "--json"], cwd=offline_dir)
            self.assertEqual(rc, 0, f"offline verify --json failed: {err}\n{out}")
            off_json = json.loads(out)
            self.assertTrue(off_json["ok"])
            self.assertTrue(off_json["splice_merkle_verified"])
            self.assertEqual(off_json["proof_bytes"], expected_bytes)

            # 4) Standalone offline human-readable `jbit verify --receipt <path>`
            rc, out, err = _run_jit(["verify", "--receipt", str(rcpt_path)], cwd=offline_dir)
            self.assertEqual(rc, 0, f"offline verify human failed: {err}\n{out}")
            self.assertIn("splice_merkle_verified: true", out)
            self.assertIn(str(expected_bytes), out)

    def test_05_compact_proof_size_at_scale_and_zero_asserts(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_v02_scale_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            for i in range(150):
                repo.commit(f"Operational record {i} for cluster CLU-{i:04d}.", item_id=f"rec_{i:04d}")
            fres = repo.forget("rec_0075", reason="scale_budget_check")
            pbytes = fres.receipt["splice_merkle_proof"]["proof_bytes"]
            self.assertLess(pbytes, 1400, f"v2 SPLICE receipt proof_bytes unexpectedly large: {pbytes} B")
            ok, errs = verify_deletion_receipt(fres.receipt, expected_public_key=repo.issuer_public_key_hex)
            self.assertTrue(ok, f"scale receipt verify failed: {errs}")

        # Verify ZERO assert statements in ALL jubilee_git src files AND this test file
        src_dir = Path(__file__).resolve().parent.parent / "src" / "jubilee_git"
        for py_path in list(sorted(src_dir.glob("*.py"))) + [Path(__file__).resolve()]:
            tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
            asserts = [n for n in ast.walk(tree) if isinstance(n, ast.Assert)]
            self.assertEqual(asserts, [], f"Forbidden assert found in {py_path.name}: {asserts}")


if __name__ == "__main__":
    unittest.main(verbosity=2)

"""Cryptographic Ed25519 receipt verification, 1-byte tamper rejection, and optional witness tests."""

from __future__ import annotations

import copy
import http.server
import json
import tempfile
import threading
import unittest
from pathlib import Path
from typing import Any, Dict, List

from jubilee_git import (
    ANCHOR_V4_SCHEMA,
    DELETION_RECEIPT_DOMAIN_TAG,
    JitRepo,
    JitWitnessError,
    verify_deletion_receipt,
    verify_deletion_receipt_file,
    verify_receipt_offline,
)


class TestCryptoAndWitness(unittest.TestCase):
    def test_01_ed25519_receipt_offline_verify_and_1byte_tamper_rejection(self) -> None:
        with tempfile.TemporaryDirectory(prefix="jit_crypto_") as tmp:
            tmp_path = Path(tmp)
            repo = JitRepo.init(tmp_path / ".jit")
            repo.commit("Keep me safe fact-1001-ok", item_id="keep_1")
            repo.commit("Delete me secret SEC-9001-BAD", item_id="del_root")
            repo.commit("Derived from secret", item_id="del_child", parents=("del_root",))

            exported = tmp_path / "receipt.json"
            fres = repo.forget("del_root", cascade=True, reason="soc2_erasure", receipt_path=exported)
            receipt = fres.receipt

            self.assertEqual(receipt["domain_tag"], DELETION_RECEIPT_DOMAIN_TAG)
            self.assertTrue(receipt["hot_eq_cold_verified"])
            self.assertTrue(receipt["sticky_cstar_locked"])
            self.assertEqual(receipt["issuer_public_key"], repo.issuer_public_key_hex)

            # Standalone offline verification (ZERO repo access required)
            offline = verify_receipt_offline(exported)
            self.assertTrue(offline["ok"], f"Offline receipt verify failed: {offline['errors']}")
            ok_raw, errs_raw = verify_deletion_receipt(receipt)
            self.assertTrue(ok_raw, f"Raw receipt verify failed: {errs_raw}")

            # 1) Mutate 1 character/value in EVERY critical field -> MUST FAIL CLOSED!
            mutations: List[tuple[str, Dict[str, Any]]] = []

            def _mut(label: str, mutator) -> None:
                c = copy.deepcopy(receipt)
                mutator(c)
                mutations.append((label, c))

            def _flip_hex(h: str) -> str:
                return ("1" if h[0] == "0" else "0") + h[1:]

            _mut("reason", lambda d: d.__setitem__("reason", "soc2_erasurE"))
            _mut("post_serve_digest", lambda d: d.__setitem__("post_serve_digest", _flip_hex(d["post_serve_digest"])))
            _mut("pre_serve_digest", lambda d: d.__setitem__("pre_serve_digest", _flip_hex(d["pre_serve_digest"])))
            _mut("signature_hex", lambda d: d.__setitem__("signature_hex", _flip_hex(d["signature_hex"])))
            _mut("issuer_public_key", lambda d: d.__setitem__("issuer_public_key", _flip_hex(d["issuer_public_key"])))
            _mut("excised_ids", lambda d: d.__setitem__("excised_ids", ["del_root"]))
            _mut("cascade_descendants", lambda d: d.__setitem__("cascade_descendants", []))
            _mut("branch", lambda d: d.__setitem__("branch", "main2"))
            _mut("hot_eq_cold_verified", lambda d: d.__setitem__("hot_eq_cold_verified", False))
            _mut("sticky_cstar_locked", lambda d: d.__setitem__("sticky_cstar_locked", False))
            _mut("wal_seq", lambda d: d.__setitem__("wal_seq", d["wal_seq"] + 1))
            _mut("extra_field", lambda d: d.__setitem__("injected", "evil"))

            for label, tampered in mutations:
                ok_t, errs_t = verify_deletion_receipt(tampered)
                self.assertFalse(ok_t, f"Tampered receipt ({label}) unexpectedly PASSED verification!")
                self.assertGreater(len(errs_t), 0)

            # 2) Mutate 1 raw byte in the saved receipt JSON file -> MUST FAIL CLOSED!
            raw_bytes = bytearray(exported.read_bytes())
            idx = raw_bytes.index(b"soc2_erasure")
            raw_bytes[idx] ^= 0x01  # flip 1 bit!
            tampered_file = tmp_path / "tampered_receipt.json"
            tampered_file.write_bytes(bytes(raw_bytes))

            ok_f, errs_f, _ = verify_deletion_receipt_file(tampered_file)
            self.assertFalse(ok_f, "1-bit flipped receipt file unexpectedly PASSED!")
            self.assertGreater(len(errs_f), 0)

            # Repo verify with tampered receipt MUST also fail
            vres_bad = repo.verify(receipt_path=tampered_file, permutations=3)
            self.assertFalse(vres_bad.ok)
            self.assertFalse(vres_bad.receipts_ok)

    def test_02_optional_external_witness_zero_plaintext_and_https_guard(self) -> None:
        received_requests: List[Dict[str, Any]] = []
        received_raw_bodies: List[str] = []

        class _MockWitnessHandler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                length = int(self.headers.get("Content-Length", "0"))
                raw = self.rfile.read(length).decode("utf-8")
                received_raw_bodies.append(raw)
                body = json.loads(raw)
                received_requests.append({"path": self.path, "body": body})
                resp = {
                    "schema_version": ANCHOR_V4_SCHEMA,
                    "witness_id": "mock-jubilee-witness-v4",
                    "log_index": 1,
                    "commit_epoch": body["commit_epoch"],
                    "post_serve_digest": body["post_serve_digest"],
                    "status": "WITNESSED",
                }
                encoded = json.dumps(resp).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(encoded)))
                self.end_headers()
                self.wfile.write(encoded)

            def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
                return

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MockWitnessHandler)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()

        try:
            with tempfile.TemporaryDirectory(prefix="jit_witness_") as tmp:
                tmp_path = Path(tmp)
                repo = JitRepo.init(tmp_path / ".jit")
                secret_phrase = "SUPER_CONFIDENTIAL_HIPAA_PATIENT_RECORD_778899"
                secret_source = "ehr://clinic-private/patient-778899"
                repo.commit(secret_phrase, item_id="patient_secret_778899", source=secret_source)

                # Reject insecure non-loopback HTTP URLs fail-closed!
                repo.commit("Another temp item", item_id="temp_http_check")
                with self.assertRaises(JitWitnessError):
                    repo.forget("temp_http_check", witness_url="http://example.com/api/v4/anchor")

                # Loopback mock witness succeeds and receives ZERO plaintext!
                exported = tmp_path / "witnessed_receipt.json"
                fres = repo.forget(
                    "patient_secret_778899",
                    reason="hipaa_erasure",
                    receipt_path=exported,
                    witness_url=f"http://127.0.0.1:{port}",
                )

                self.assertEqual(len(received_requests), 1)
                self.assertEqual(received_requests[0]["path"], "/api/v4/anchor")
                sent_body = received_requests[0]["body"]
                sent_raw = received_raw_bodies[0]

                # Strictly zero plaintext memory content, item IDs, or source URIs transmitted!
                self.assertNotIn(secret_phrase, sent_raw)
                self.assertNotIn("patient_secret_778899", sent_raw)
                self.assertNotIn(secret_source, sent_raw)
                self.assertEqual(sent_body["schema_version"], ANCHOR_V4_SCHEMA)
                self.assertEqual(sent_body["post_serve_digest"], fres.post_serve_digest)
                self.assertEqual(sent_body["excised_count"], 1)
                self.assertTrue(sent_body["hot_eq_cold_verified"])
                self.assertTrue(sent_body["sticky_cstar_locked"])

                # Witness envelope attached AND local Ed25519 receipt signature STILL verifies offline!
                self.assertIsNotNone(fres.receipt["external_witness"])
                self.assertEqual(
                    fres.receipt["external_witness"]["witness_response"]["status"],
                    "WITNESSED",
                )
                ok_w, errs_w, _ = verify_deletion_receipt_file(exported)
                self.assertTrue(ok_w, f"Witnessed receipt failed offline verification: {errs_w}")
                self.assertTrue(repo.verify(receipt_path=exported, permutations=5).ok)
        finally:
            server.shutdown()
            server.server_close()


if __name__ == "__main__":
    unittest.main()

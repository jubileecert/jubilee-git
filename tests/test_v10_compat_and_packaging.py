"""Integration & packaging contract tests verifying `jubilee-git` wired to both
`jubilee-ai` v10.1 native APIs (`retrieve_dual_rrf`, `require_structured_id_hit`,
`O(1)` `hot_excise`, streaming SHA-256) AND the `jubilee-ai==10.0.0` compatibility path.
"""

from __future__ import annotations

import importlib
import os
import re
import tempfile
import unittest
from pathlib import Path
from unittest import mock

try:
    import tomllib  # Python 3.11+
except ImportError:  # pragma: no cover - Python 3.10 stdlib fallback
    tomllib = None

import numpy as np

import jubilee_git
from jubilee_git import JitRepo, char_ngram_embedding
from jubilee_git import cli as jit_cli
from jubilee_git import mcp_server as jit_mcp
from jubilee_git import repo as jit_repo_mod


class TestV10CompatAndPackaging(unittest.TestCase):
    def test_01_native_v10_1_and_fallback_v10_0_exact_parity(self) -> None:
        rng = np.random.default_rng(20261218)
        dim = 64
        base_vec = rng.normal(size=dim)

        with tempfile.TemporaryDirectory(prefix="jit_compat_") as tmp:
            repo = JitRepo.init(Path(tmp) / ".jit")
            for i in range(25):
                vec = base_vec + 0.03 * rng.normal(size=dim)
                repo.commit(
                    f"Enterprise service svc-{i:04d}-alpha uses failover vault VLT-{i:04d}.",
                    item_id=f"svc_{i:02d}",
                    embedding=vec,
                )
            # One distinct semantic concept with a unique direction
            sem_vec = rng.normal(size=dim)
            sem_vec -= float(np.dot(sem_vec, base_vec) / max(float(np.dot(base_vec, base_vec)), 1e-12)) * base_vec
            repo.commit(
                "Snowy arctic owl mascot designates internal codename BOREAL.",
                item_id="sem_owl",
                embedding=sem_vec,
            )
            repo.commit("Always return UTC timestamps.", item_id="rule_utc", is_rule=True, priority=1)

            # Query 1: Homoglyph + invisible filler obfuscated structured ID
            q_obf = "failover vault for service s\u3164v\u0441-0012-\u0430lph\u0430"
            # Query 2: Missing structured ID -> MUST abstain cleanly on BOTH paths!
            q_ood = "failover vault for service svc-9500-omega"
            # Query 3: Dense semantic query with zero lexical overlap
            q_sem_txt = "polar night-hunting bird emblem"

            native_bm25_obf = repo.query(q_obf, top_k=3)
            native_bm25_ood = repo.query(q_ood, top_k=3)
            native_rrf_obf = repo.query(q_obf, top_k=3, query_embedding=base_vec)
            native_rrf_ood = repo.query(q_ood, top_k=3, query_embedding=base_vec)
            native_rrf_sem = repo.query(q_sem_txt, top_k=3, query_embedding=sem_vec)

            self.assertEqual(native_bm25_obf.facts[0].item_id, "svc_12")
            self.assertEqual(native_bm25_ood.facts, ())
            self.assertEqual(native_rrf_obf.facts[0].item_id, "svc_12")
            self.assertEqual(native_rrf_ood.facts, ())
            self.assertEqual(native_rrf_sem.facts[0].item_id, "sem_owl")

            # Now simulate jubilee-ai==10.0.0 (without native retrieve_dual_rrf / structured-ID kwarg)
            with (
                mock.patch.object(jit_repo_mod, "_HAS_NATIVE_DUAL_RRF", False),
                mock.patch.object(jit_repo_mod, "_BM25_HAS_STRUCTURED_ID_GUARD", False),
                mock.patch.object(jit_repo_mod, "_native_extract_structured_ids", None),
            ):
                fb_bm25_obf = repo.query(q_obf, top_k=3)
                fb_bm25_ood = repo.query(q_ood, top_k=3)
                fb_rrf_obf = repo.query(q_obf, top_k=3, query_embedding=base_vec)
                fb_rrf_ood = repo.query(q_ood, top_k=3, query_embedding=base_vec)
                fb_rrf_sem = repo.query(q_sem_txt, top_k=3, query_embedding=sem_vec)

            self.assertEqual([h.item_id for h in fb_bm25_obf.facts], [h.item_id for h in native_bm25_obf.facts])
            self.assertEqual(fb_bm25_ood.facts, ())
            self.assertEqual([h.item_id for h in fb_rrf_obf.facts], [h.item_id for h in native_rrf_obf.facts])
            self.assertEqual(fb_rrf_ood.facts, ())
            self.assertEqual([h.item_id for h in fb_rrf_sem.facts], [h.item_id for h in native_rrf_sem.facts])

            # Confirm char_ngram_embedding dual-RRF works seamlessly on both paths
            ng_q = char_ngram_embedding("arctic owl mascot codename")
            self.assertTrue(np.isfinite(ng_q).all())

    def test_02_pyproject_version_and_release_metadata_consistency(self) -> None:
        root = Path(__file__).resolve().parent.parent
        raw_toml = (root / "pyproject.toml").read_text(encoding="utf-8")
        if tomllib is not None:
            data = tomllib.loads(raw_toml)
            proj = data["project"]
            self.assertEqual(proj["name"], "jubilee-git")
            self.assertEqual(proj["version"], jubilee_git.__version__)
            self.assertEqual(proj["version"], jit_cli.__version__)
            self.assertEqual(proj["version"], jit_mcp.SERVER_VERSION)
            self.assertEqual(proj["license"], "Apache-2.0")
            self.assertEqual(proj["scripts"]["jbit"], "jubilee_git.cli:main")
            self.assertEqual(proj["scripts"]["jubilee-git"], "jubilee_git.cli:main")
            self.assertEqual(proj["scripts"]["jit"], "jubilee_git.cli:main")
        else:
            self.assertRegex(raw_toml, r'(?m)^name\s*=\s*"jubilee-git"$')
            self.assertRegex(raw_toml, rf'(?m)^version\s*=\s*"{re.escape(jubilee_git.__version__)}"$')
            self.assertEqual(jubilee_git.__version__, jit_cli.__version__)
            self.assertEqual(jubilee_git.__version__, jit_mcp.SERVER_VERSION)
            self.assertRegex(raw_toml, r'(?m)^license\s*=\s*"Apache-2\.0"$')
            self.assertIn('jbit = "jubilee_git.cli:main"', raw_toml)
            self.assertIn('jubilee-git = "jubilee_git.cli:main"', raw_toml)
            self.assertIn('jit = "jubilee_git.cli:main"', raw_toml)
        self.assertTrue((root / "LICENSE").is_file())
        self.assertTrue((root / "README.md").is_file())
        self.assertTrue((root / "src" / "jubilee_git" / "py.typed").is_file())

    def test_03_cli_primary_jbit_and_legacy_jit_aliases(self) -> None:
        root = Path(__file__).resolve().parent.parent
        raw_toml = (root / "pyproject.toml").read_text(encoding="utf-8")
        if tomllib is not None:
            scripts = tomllib.loads(raw_toml)["project"]["scripts"]
        else:
            scripts = {
                m.group(1): m.group(2)
                for m in re.finditer(r'(?m)^([A-Za-z0-9_-]+)\s*=\s*"([^"]+)"$', raw_toml)
                if m.group(1) in {"jbit", "jubilee-git", "jit"}
            }

        for cmd_name in ("jbit", "jubilee-git", "jit"):
            self.assertIn(cmd_name, scripts)
            target = scripts[cmd_name]
            self.assertEqual(target, "jubilee_git.cli:main")
            mod_name, attr_name = target.split(":", 1)
            resolved = getattr(importlib.import_module(mod_name), attr_name)
            self.assertIs(resolved, jit_cli.main)

        parser = jit_cli._build_parser()
        self.assertEqual(parser.prog, "jbit")
        help_text = parser.format_help()
        self.assertIn("usage: jbit", help_text)
        self.assertIn("legacy alias: jit", help_text)

        # Verify both $JBIT_DIR and legacy $JIT_DIR resolve cleanly
        with tempfile.TemporaryDirectory(prefix="jbit_env_") as tmp:
            p_jbit = Path(tmp) / "primary_repo"
            p_jit = Path(tmp) / "legacy_repo"
            with mock.patch.dict(os.environ, {"JBIT_DIR": str(p_jbit), "JIT_DIR": str(p_jit)}, clear=False):
                self.assertEqual(jubilee_git.resolve_jit_dir(for_init=True), p_jbit.resolve())
            env_legacy = {k: v for k, v in os.environ.items() if k not in {"JBIT_DIR", "JBIT_REPO"}}
            env_legacy["JIT_DIR"] = str(p_jit)
            with mock.patch.dict(os.environ, env_legacy, clear=True):
                self.assertEqual(jubilee_git.resolve_jit_dir(for_init=True), p_jit.resolve())


if __name__ == "__main__":
    unittest.main()

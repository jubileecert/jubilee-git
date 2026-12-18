"""jubilee-git (`jit`) — Git for AI Agent Memory powered by Apache-2.0 `jubilee-ai`."""

from __future__ import annotations

from .crypto import (
    ANCHOR_V4_SCHEMA,
    DELETION_RECEIPT_DOMAIN_TAG,
    DELETION_RECEIPT_SCHEMA,
    compute_content_sha256,
    verify_deletion_receipt,
    verify_deletion_receipt_file,
)
from .demo import run_demo
from .embeddings import (
    DEFAULT_EMBEDDING_DIM,
    char_ngram_embedding,
    load_sentence_transformer_embedder,
)
from .errors import (
    JitBranchError,
    JitDuplicateItemError,
    JitError,
    JitIntegrityError,
    JitNotFoundError,
    JitRepoNotFoundError,
    JitStickyBlockedError,
    JitWitnessError,
)
from .mcp_server import JitMcpServer, run_mcp_stdio_server
from .repo import (
    BranchStatus,
    CommitResult,
    FactRecord,
    ForgetResult,
    JitRepo,
    QueryHit,
    QueryResult,
    RuleRecord,
    VerifyResult,
    resolve_jit_dir,
    verify_receipt_offline,
)

__version__ = "0.1.0"

__all__ = [
    "ANCHOR_V4_SCHEMA",
    "BranchStatus",
    "CommitResult",
    "DEFAULT_EMBEDDING_DIM",
    "DELETION_RECEIPT_DOMAIN_TAG",
    "DELETION_RECEIPT_SCHEMA",
    "FactRecord",
    "ForgetResult",
    "JitBranchError",
    "JitDuplicateItemError",
    "JitError",
    "JitIntegrityError",
    "JitMcpServer",
    "JitNotFoundError",
    "JitRepo",
    "JitRepoNotFoundError",
    "JitStickyBlockedError",
    "JitWitnessError",
    "QueryHit",
    "QueryResult",
    "RuleRecord",
    "VerifyResult",
    "__version__",
    "char_ngram_embedding",
    "compute_content_sha256",
    "load_sentence_transformer_embedder",
    "resolve_jit_dir",
    "run_demo",
    "run_mcp_stdio_server",
    "verify_deletion_receipt",
    "verify_deletion_receipt_file",
    "verify_receipt_offline",
]

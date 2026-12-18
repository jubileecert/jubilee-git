"""jubilee-git (`jit`) — Git for AI Agent Memory powered by Apache-2.0 `jubilee-ai`."""

from __future__ import annotations

from .crypto import (
    ANCHOR_V4_SCHEMA,
    DELETION_RECEIPT_DOMAIN_TAG,
    DELETION_RECEIPT_DOMAIN_TAG_V1,
    DELETION_RECEIPT_DOMAIN_TAG_V2,
    DELETION_RECEIPT_SCHEMA,
    DELETION_RECEIPT_SCHEMA_V1,
    DELETION_RECEIPT_SCHEMA_V2,
    SPLICE_GIT_DOMAIN_TAG,
    SPLICE_MERKLE_ALGORITHM,
    compute_content_sha256,
    compute_splice_branch_config_digest,
    compute_splice_item_commitment,
    splice_radix_available,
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

__version__ = "0.2.0"

__all__ = [
    "ANCHOR_V4_SCHEMA",
    "BranchStatus",
    "CommitResult",
    "DEFAULT_EMBEDDING_DIM",
    "DELETION_RECEIPT_DOMAIN_TAG",
    "DELETION_RECEIPT_DOMAIN_TAG_V1",
    "DELETION_RECEIPT_DOMAIN_TAG_V2",
    "DELETION_RECEIPT_SCHEMA",
    "DELETION_RECEIPT_SCHEMA_V1",
    "DELETION_RECEIPT_SCHEMA_V2",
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
    "SPLICE_GIT_DOMAIN_TAG",
    "SPLICE_MERKLE_ALGORITHM",
    "VerifyResult",
    "__version__",
    "char_ngram_embedding",
    "compute_content_sha256",
    "compute_splice_branch_config_digest",
    "compute_splice_item_commitment",
    "load_sentence_transformer_embedder",
    "resolve_jit_dir",
    "run_demo",
    "run_mcp_stdio_server",
    "splice_radix_available",
    "verify_deletion_receipt",
    "verify_deletion_receipt_file",
    "verify_receipt_offline",
]

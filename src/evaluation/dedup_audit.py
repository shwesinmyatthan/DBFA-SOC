"""SHA-256 row digest helper for deduplication provenance audits. Not a full bundle evaluator."""
import hashlib


def row_digest(row):
    return hashlib.sha256(repr(tuple(row)).encode()).hexdigest()

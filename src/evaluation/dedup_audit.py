"""Exact SHA-256 row deduplication audit helper."""
import hashlib


def row_digest(row):
    return hashlib.sha256(repr(tuple(row)).encode()).hexdigest()

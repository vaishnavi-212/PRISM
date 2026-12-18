"""Eligibility for the original P99 training queue, independent of GPU profiles."""

BACKEND = "kubernetes"


def require_measured(stats, frame=None):
    if (stats or {}).get("collection_backend") != BACKEND:
        raise ValueError("P99 training requires a fresh Kubernetes dataset with matching fingerprints")
    if frame is not None and (
        frame.empty or "collection_backend" not in frame or frame.collection_backend.isna().any()
        or not frame.collection_backend.eq(BACKEND).all()
    ):
        raise ValueError("Missing or inconsistent P99 row provenance")

"""Compare RAW embeddings, including row identity and failure masks."""
import numpy as np

from .common import EncodingResult


def compare_results(reference: EncodingResult, candidate: EncodingResult, *,
                    atol: float = 2e-4, relative_l2_tol: float = 1e-5) -> dict:
    """Use the original audit's two independent per-molecule thresholds.

    Inputs must already represent the same molecules in the same order.
    This is not numpy.allclose's combined atol+rtol criterion.
    """
    if atol < 0 or relative_l2_tol < 0 or not np.isfinite([atol, relative_l2_tol]).all():
        raise ValueError("Comparison tolerances must be finite and nonnegative")
    if reference.embeddings.shape != candidate.embeddings.shape:
        raise ValueError("Embedding shapes differ")
    mask_equal = bool(np.array_equal(reference.valid_mask, candidate.valid_mask))
    joint = reference.valid_mask & candidate.valid_mask
    report = {
        "rows": len(joint), "compared_rows": int(joint.sum()),
        "mask_equal": mask_equal,
        "mask_mismatch_rows": np.flatnonzero(reference.valid_mask != candidate.valid_mask).tolist(),
        "atol": atol, "relative_l2_tol": relative_l2_tol,
    }
    if not joint.any():
        return dict(report, passed=False, reason="No jointly successful rows to compare")
    a = reference.embeddings[joint].astype(np.float64)
    b = candidate.embeddings[joint].astype(np.float64)
    abs_diff = np.max(np.abs(a - b), axis=1)
    relative_l2 = np.linalg.norm(a - b, axis=1) / np.maximum(np.linalg.norm(a, axis=1), 1e-15)
    denominator = np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1)
    nonzero = denominator > 0
    cosine = (a[nonzero] * b[nonzero]).sum(1) / denominator[nonzero]
    bad = (abs_diff > atol) | (relative_l2 > relative_l2_tol)
    return dict(report, passed=bool(mask_equal and not bad.any()),
                max_absolute_difference=float(abs_diff.max()),
                max_relative_l2=float(relative_l2.max()),
                min_cosine_similarity=float(cosine.min()) if len(cosine) else None,
                zero_norm_pairs=int((~nonzero).sum()),
                exceeded_rows=np.flatnonzero(joint)[bad].tolist())


def compare_files(reference_path, candidate_path, **kwargs):
    """Compare CLI results only when explicit row identities agree."""
    with np.load(reference_path, allow_pickle=False) as a, np.load(candidate_path, allow_pickle=False) as b:
        for key in ("ids", "smiles", "row_index"):
            if key not in a or key not in b:
                raise ValueError(f"Both files must contain {key!r} for identity checking")
            if not np.array_equal(a[key], b[key]):
                raise ValueError(f"Input row identity differs: {key}")
        results = []
        for source in (a, b):
            errors = [str(e) or None for e in source["errors"]]
            results.append(EncodingResult(source["embeddings"], source["valid_mask"], errors))
    return compare_results(*results, **kwargs)


"""The portable result contract; it contains no model or AL dependencies."""
from dataclasses import dataclass, field
from typing import Any

import numpy as np


@dataclass
class EncodingResult:
    """One output row per input, including failures.

    ``valid_mask`` denotes successful finite model output, not a chemical
    validation certificate. Invalid rows are placeholders and must be masked
    before training, averaging or fitting a transform.
    """

    embeddings: np.ndarray
    valid_mask: np.ndarray
    errors: list[str | None]
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self):
        self.embeddings = np.asarray(self.embeddings, dtype=np.float32)
        self.valid_mask = np.asarray(self.valid_mask, dtype=np.bool_)
        if self.embeddings.ndim != 2:
            raise ValueError("embeddings must be a two-dimensional [rows, dimensions] array")
        rows = self.embeddings.shape[0]
        if self.valid_mask.shape != (rows,) or len(self.errors) != rows:
            raise ValueError("Embedding rows, validity mask and errors must have the same row count")
        if not np.isfinite(self.embeddings[self.valid_mask]).all():
            raise ValueError("Successful embedding rows must contain finite values")
        if any(error is not None and not isinstance(error, str) for error in self.errors):
            raise TypeError("Each error must be text or None")
        if any(self.errors[i] is not None for i in np.flatnonzero(self.valid_mask)):
            raise ValueError("Successful rows cannot also have an error")
        if any(self.errors[i] is None for i in np.flatnonzero(~self.valid_mask)):
            raise ValueError("Failed rows must include an error description")


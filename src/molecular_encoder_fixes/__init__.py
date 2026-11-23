"""Small, lazy imports: install each model in its own documented environment."""
from .common import EncodingResult

__version__ = "0.1.0"


def create_encoder(model: str, **kwargs):
    """Construct a corrected encoder without importing unrelated backends."""
    if model == "molformer_hf":
        from .molformer import MolFormerEncoder
        return MolFormerEncoder(**kwargs)
    if model in {"unimol2_84m", "unimol2_1p1b"}:
        from .unimol2 import UniMol2Encoder
        return UniMol2Encoder(size="84m" if model.endswith("84m") else "1.1b", **kwargs)
    if model == "grover":
        from .grover import GroverEncoder
        return GroverEncoder(**kwargs)
    raise ValueError(f"Unknown model {model!r}; use molformer_hf, unimol2_84m, unimol2_1p1b, grover")


__all__ = ["EncodingResult", "create_encoder", "__version__"]


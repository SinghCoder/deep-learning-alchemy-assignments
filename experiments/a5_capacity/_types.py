"""Shared typed options for experiment-specific language models."""
import torch
from typing_extensions import TypedDict


class ModelOptions(TypedDict, total=False):
    """Optional keyword arguments accepted by AutoregressiveLM."""
    dtype: torch.dtype  # Parameter and activation dtype.
    qk_norm: bool  # Apply query/key normalization.
    tie_word_embeddings: bool  # Share token embedding and output weights.
    dropout: float  # Residual and attention dropout probability.


class RouterMetrics(TypedDict, total=False):
    """Per-layer routing measurements returned by diagnostics."""
    load_cv: float  # Coefficient of variation across expert token loads.
    entropy: float | None  # Normalized router entropy; absent for random routing.
    mean_max_probability: float | None  # Mean top router probability; absent for random routing.
    loads: list[float]  # Fraction of assignments sent to each expert.

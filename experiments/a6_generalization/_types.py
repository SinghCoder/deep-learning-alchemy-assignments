"""Static shapes for A6's JSON reference bundles and arrays."""

from typing import TypedDict

import numpy as np
from numpy.typing import NDArray

JSONValue = str | int | float | bool | None | list['JSONValue'] | dict[str, 'JSONValue']
"""JSON-compatible scalar, array, or object value."""
TokenArray = NDArray[np.generic]
"""NumPy token IDs loaded from the staged dataset."""
FloatArray = NDArray[np.float64]
"""Double-precision result array used by analysis helpers."""


class TrainingPoint(TypedDict):
    """One logged point from model training."""

    # Optimizer update represented by this checkpoint.
    step: int
    # Fractional training epochs completed at this update.
    epochs: float
    # Mean held-out negative log-likelihood at this update.
    validation_nll: float


class ValidationRecord(TypedDict):
    """Validation measurement associated with an optimizer step."""

    # Optimizer update represented by this measurement.
    step: int
    # Mean negative log-likelihood on validation tokens.
    validation_nll: float


class RunRecord(TypedDict, total=False):
    """Optional metadata and metrics for one supplied run."""

    # Model family used by the experiment.
    architecture: str
    # Effective batch size in tokens/sequences as configured by the run.
    batch: int
    # Relative path to the saved model state.
    checkpoint: str
    # Additional experiment-specific settings.
    config: dict[str, JSONValue]
    # Seed controlling the training data order or generation.
    data_seed: int
    # Transformer depth.
    depth: int
    # Number of full passes requested for training.
    epochs: int
    # Per-update validation metrics.
    history: list[ValidationRecord]
    # Human-readable run label.
    id: str
    # Learning rate used for optimization.
    lr: float
    # Number of training examples.
    ntrain: int
    # Number of trainable model parameters.
    parameters: int
    # Stable machine-readable run identifier.
    run_id: str
    # Learning-rate schedule name.
    schedule: str
    # Random seed used for model initialization/training.
    seed: int
    # Completion/readiness marker from the release manifest.
    state: str
    # Estimated training compute in floating-point operations.
    training_flops: float
    # Validation NLL history without step metadata.
    validation_history: list[float]
    # Final validation negative log-likelihood.
    validation_nll: float
    # Weight-decay coefficient.
    wd: float
    # Transformer hidden width.
    width: int


class RunBundle(TypedDict, total=False):
    """Top-level fields shared by supplied A6 run bundles."""

    # Reference baseline run when the dataset provides one.
    baseline: RunRecord
    # Comparison scope and criteria described by the release.
    comparison: dict[str, JSONValue]
    # Default baseline run in manifests that distinguish it.
    default_baseline: RunRecord
    # Number of runs expected in the full experiment.
    expected_runs: int
    # Primary reported metric name.
    metric: str
    # Runs not yet completed in a partial release.
    pending: list[JSONValue]
    # Whether all expected runs are available.
    ready: bool
    # Registry metadata for the supplied experiment.
    registry: list[JSONValue]
    # Completed experiment runs.
    runs: list[RunRecord]
    # Version of the release bundle schema.
    schema_version: int
    # Run-selection rule for the supplied results.
    selection: dict[str, JSONValue]
    # Experiment setting shared by the bundle.
    setting: dict[str, JSONValue]


class EnsembleMember(TypedDict):
    """Metadata and validation result for one ensemble member."""

    # Attention dropout rate for this member.
    attention_dropout: float
    # Training epochs completed by this member.
    epochs: int
    # Stable run identifier.
    id: str
    # Learning rate used for this member.
    lr: float
    # Random seed used for this member.
    seed: int
    # Relative path to this member's validation logits.
    validation_logits: str
    # Member's standalone validation NLL.
    validation_nll: float
    # Weight-decay coefficient used for this member.
    wd: float


class EnsembleCurve(TypedDict):
    """Files and metrics for a validation ensemble curve."""

    # Relative path to per-chunk ensemble losses.
    chunk_losses_file: str
    # NPZ key containing the per-chunk losses.
    chunk_losses_key: str
    # Mean validation NLL at each ensemble size.
    ensemble_validation_nll: list[float]


class ParameterRun(TypedDict):
    """Single-model scaling result with reproducibility metadata."""

    # Transformer depth.
    depth: int
    # Transformer hidden width.
    width: int
    # Initialization/training random seed.
    seed: int
    # Relative path to the saved checkpoint.
    checkpoint: str
    # Trainable parameter count.
    parameters: int
    # Final validation negative log-likelihood.
    validation_nll: float


class LRWDRun(TypedDict):
    """Validation outcome for one learning-rate/decay pair."""

    # Learning rate used for this run.
    lr: float
    # Weight-decay coefficient used for this run.
    wd: float
    # Final validation negative log-likelihood.
    validation_nll: float


class EnsembleBank(TypedDict):
    """Grouped ensemble candidates and shared default training length."""

    # Default number of epochs for ensemble members.
    default_epochs: int
    # Candidate members grouped by experiment setting.
    groups: dict[str, list[EnsembleMember]]


class EnsembleCurveBundle(TypedDict):
    """Top-level validation curves grouped by ensemble setting."""

    # Shared number of epochs used for ensemble candidates.
    default_epochs: int
    # Validation curves keyed by ensemble setting.
    groups: dict[str, EnsembleCurve]
    # Loss metric represented by the curves.
    metric: str


class EnsembleCurveResult(TypedDict):
    """Loaded validation curve and its per-chunk losses."""

    # Relative path to the per-chunk loss archive.
    chunk_losses_file: str
    # NPZ key containing the per-chunk losses.
    chunk_losses_key: str
    # Mean validation NLL at each ensemble size.
    ensemble_validation_nll: list[float]
    # Validation losses indexed by ensemble size and chunk.
    chunk_losses: NDArray[np.float32]

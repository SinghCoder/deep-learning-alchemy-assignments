"""Static data shapes shared by the Hessian experiment launchers and measurements."""

from __future__ import annotations

from pathlib import Path
from typing import TypeAlias, TypedDict

from train import TrainConfig


class EigenPairs(TypedDict):
    """Eigenvalue summaries and vector diagnostics."""

    values: list[float]  # Ritz eigenvalues.
    residuals: list[float]  # Relative eigenpair residuals.
    family_fractions: list[dict[str, float]]  # Squared norm share by parameter family.
    gradient_overlap: list[float]  # Inner product of each vector with the probe gradient.


class FamilyMeasurement(TypedDict):
    """Largest eigenpair estimate for one parameter family."""

    lambda_max: float  # Largest block eigenvalue.
    residual: float  # Relative residual of that eigenpair.
    size: int  # Number of scalar parameters in the block.


class TensorMeasurement(TypedDict):
    """Curvature and scale diagnostics for one parameter tensor."""

    lambda_max: float  # Largest eigenvalue of the tensor's diagonal block.
    residual: float  # Relative residual of that eigenpair.
    rms: float  # Root-mean-square parameter value.
    gradient_norm: float  # Probe-gradient norm restricted to this tensor.


class DensityRun(TypedDict):
    """One stochastic Lanczos quadrature sample."""

    iterations: int  # Number of Lanczos iterations completed.
    ritz: list[float]  # Ritz values approximating the spectrum.
    weights: list[float]  # Quadrature weights paired with Ritz values.


class EnergyMeasurement(TypedDict):
    """Probe estimates of squared Frobenius norms between blocks."""

    blocks: list[str]  # Ordered block labels for both matrix axes.
    per_probe: list[list[list[float]]]  # Probe, row-block, column-block values.


class HutchinsonMeasurement(TypedDict):
    """Stochastic estimates of normalized Hessian traces."""

    trace_per_param: list[float]  # Samples of tr(H)/parameter_count.
    squared_per_param: list[float]  # Samples of tr(H^2)/parameter_count.


class MeasureResult(TypedDict, total=False):
    """Optional sections emitted by a Hessian measurement."""

    run: str  # Source training run.
    step: int  # Checkpoint update.
    tokens: int  # Training tokens consumed at the checkpoint.
    scale: dict[str, float]  # Parameter multipliers applied before measurement.
    probe_rows: int  # Number of rows in the held-out probe batch.
    size: int  # Number of trainable scalar parameters.
    probe_loss: float  # Mean loss on the probe batch.
    gradient_norm: float  # Probe-gradient Euclidean norm.
    names: list[str]  # Trainable parameter names in flattening order.
    sizes: list[int]  # Trainable parameter sizes in flattening order.
    top: EigenPairs  # Largest eigenpairs.
    bottom: EigenPairs  # Smallest eigenpair estimate.
    lambda_max: float  # Largest measured eigenvalue.
    lambda_min: float  # Smallest measured eigenvalue.
    families: dict[str, FamilyMeasurement]  # Family-block eigenpair estimates.
    tensors: dict[str, TensorMeasurement]  # Requested tensor-block estimates.
    density_runs: list[DensityRun]  # Independent spectral-density samples.
    energy: dict[str, EnergyMeasurement]  # Requested block-energy partitions.
    hutchinson: HutchinsonMeasurement  # Hessian trace estimates.
    seconds: float  # Measurement wall time.


class _MeasureFields(TypedDict, total=False):
    """Optional measurement controls shared by callable and job inputs."""

    step: int  # Checkpoint update to measure.
    device: str  # Torch device for model and Hessian computations.
    scale: dict[str, float]  # Parameter multipliers applied before measuring.
    extremes: bool  # Whether to compute largest and smallest eigenpairs.
    top_k: int  # Number of largest eigenpairs to compute.
    families: bool  # Whether to compute family-block curvature.
    tensors: list[str]  # Parameter names whose diagonal blocks to measure.
    density_runs: int  # Number of independent density estimates.
    energy: str | tuple[str, ...]  # Block partitions for energy estimates.
    energy_probes: int  # Number of probes per energy partition.
    hutchinson_probes: int  # Number of trace-estimation probes.
    lanczos_steps: int  # Lanczos iterations for largest eigenpairs.
    bottom_steps: int  # Lanczos iterations for smallest eigenpair.
    block_steps: int  # Lanczos iterations for block eigenpairs.
    density_steps: int  # Lanczos iterations per density estimate.


class MeasureOptions(_MeasureFields):
    """Arguments for measuring one run checkpoint."""

    # The run/config supplying the model checkpoint.
    run: str | Path | TrainConfig


class _ContinuationFields(TypedDict, total=False):
    """Optional controls for a projected training continuation."""

    transform: str  # Named update transform.
    k: int  # Number of leading Hessian directions in the basis.
    steps: int  # Number of continuation updates.
    refresh: int  # Updates between Hessian basis refreshes.
    lr_scale: float  # Multiplier on the source learning-rate schedule.
    reset_momentum: bool  # Whether to clear optimizer momentum at the start.
    eval_every: int  # Validation interval in updates.
    lanczos_steps: int  # Lanczos iterations at each basis refresh.
    log: str | Path  # Optional JSONL destination.
    device: str  # Torch device for model and Hessian computations.


class ContinuationOptions(_ContinuationFields):
    """Arguments identifying and configuring a continuation."""

    # The source run/config whose optimizer state is restored.
    run: str | Path | TrainConfig
    # Checkpoint update from which training resumes.
    step: int


class MeasureJob(TypedDict):
    """Named checkpoint-measurement job."""

    name: str  # Unique result basename.
    measure: MeasureOptions  # Measurement input parameters.


ContinueJob = TypedDict(
    "ContinueJob",
    {
        "name": str,  # Unique result basename.
        "continue": ContinuationOptions,  # Continuation input parameters.
    },
)
ContinueJob.__doc__ = "Named projected-continuation job with its result basename."


class StartRecord(TypedDict):
    """Header record written before continuation updates begin."""

    kind: str  # Record discriminator: start.
    run: str  # Source run.
    step: int  # Starting checkpoint update.
    k: int  # Basis rank.
    refresh: int  # Basis refresh interval.
    lr_scale: float  # Learning-rate multiplier.
    reset_momentum: bool  # Whether optimizer momentum was cleared.
    val_loss: float  # Initial validation loss.


class RefreshRecord(TypedDict):
    """Record of a recomputed Hessian basis and its diagnostics."""

    kind: str  # Record discriminator: refresh.
    step: int  # Update where the basis becomes active.
    lr: float  # Learning rate at the refresh.
    lambda_max: float  # Largest estimated eigenvalue.
    top: list[float]  # Estimated leading eigenvalues.
    residuals: list[float]  # Relative eigenpair residuals.
    probe_loss: float  # Loss on the fixed probe batch.
    heavy_ball_threshold: float | None  # Stability threshold when momentum applies.
    basis_overlap: float | None  # Overlap with the preceding basis.
    probe_gradient_fraction: float  # Gradient norm fraction in the basis.


class StepRecord(TypedDict, total=False):
    """Per-update training metrics, with validation fields at eval steps."""

    kind: str  # Record discriminator: step.
    step: int  # Completed update count.
    lr: float  # Learning rate used for this update.
    loss: float  # Training minibatch loss.
    gradient_norm: float  # Gradient norm before clipping.
    clipped_norm: float | None  # Norm returned by gradient clipping.
    top_fraction: float  # Squared gradient share in the active basis.
    val_loss: float  # Validation loss when an evaluation was run.
    seconds: float  # Elapsed seconds when an evaluation was run.


ContinuationRecord: TypeAlias = StartRecord | RefreshRecord | StepRecord  # One emitted JSONL record.
HessianJob: TypeAlias = MeasureJob | ContinueJob  # One launcher measurement or continuation job.

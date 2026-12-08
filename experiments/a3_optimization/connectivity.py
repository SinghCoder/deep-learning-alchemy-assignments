"""Validation loss along the line between two checkpoints, and of their ensemble.

A checkpoint is named by (run_name, step): step N is the kept training
checkpoint `step_N.pt`, and step None is the run's final saved model.
"""

from __future__ import annotations

import json
import math
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, TypedDict, cast
from typing_extensions import Unpack

import modal

if TYPE_CHECKING:
    import torch

from modal_utils import (
    MODAL_ENVIRONMENT,
    MODAL_MODEL_DIR,
    VOLUME_MOUNTS,
    build_image,
    timestamped_modal_app_name,
)


# PairRef identifies a saved checkpoint by run name and optional step.
PairRef = tuple[str, int | None]
# PairSpec identifies the two checkpoints whose interpolation is measured.
PairSpec = tuple[PairRef, PairRef]


class MeasureOptions(TypedDict, total=False):
    """Optional inputs accepted by one checkpoint-pair measurement."""

    # Interpolation coefficients between checkpoint parameters.
    alphas: Sequence[float]
    # Whether to score the equal-weight probability ensemble.
    ensemble: bool
    # Device used for evaluation.
    device: str
    # Evaluation precision mode.
    precision: str
    # Optional precomputed validation batches.
    batches: Sequence[torch.Tensor]


class MeasureRow(TypedDict, total=False):
    """JSON-serializable interpolation results and source checkpoint metadata."""

    # First source checkpoint path.
    a: str
    # Second source checkpoint path.
    b: str
    # Interpolation coefficients between the two checkpoints.
    alphas: list[float]
    # Validation loss at each interpolation coefficient.
    interpolation: list[float]
    # Optional validation loss of the probability ensemble.
    ensemble: float
    # First run identifier, populated by measure_pairs.
    run_a: str
    # First checkpoint update; None selects final weights.
    step_a: int | None
    # Second run identifier, populated by measure_pairs.
    run_b: str
    # Second checkpoint update; None selects final weights.
    step_b: int | None

ALPHAS = (0.0, 0.25, 0.5, 0.75, 1.0)
EVAL_BATCH_SIZE = 64


def checkpoint_path(
    model_dir: str | Path, run_name: str, step: int | None = None
) -> Path:
    run_dir = Path(model_dir) / run_name
    return run_dir if step is None else run_dir / f"step_{step}.pt"


def _val_batches() -> list[torch.Tensor]:
    from data import DEFAULT_DATA_SEED, dclm_val_dataset, load_token_dataset
    from utils import create_batches

    dataset = load_token_dataset(dclm_val_dataset(), role="val", data_seed=DEFAULT_DATA_SEED)
    from utils import TokenDataset

    return list(create_batches(cast(TokenDataset, dataset), EVAL_BATCH_SIZE))


def _ensemble_loss(
    model_a: torch.nn.Module,
    model_b: torch.nn.Module,
    batches: Sequence[torch.Tensor],
    device: str | torch.device,
    precision: str,
) -> float:
    """NLL of the 0.5/0.5 mixture of the two models' next-token probabilities."""
    import torch
    import torch.nn.functional as F
    from utils import autocast_context

    total_nll, total_tokens = 0.0, 0
    with torch.no_grad():
        for input_ids in batches:
            input_ids = input_ids.to(device)
            targets = input_ids[..., 1:].unsqueeze(-1)
            log_probs = []
            for model in (model_a, model_b):
                with autocast_context(precision, device=device):
                    logits = model(input_ids=input_ids)
                log_probs.append(
                    F.log_softmax(logits[..., :-1, :].float(), dim=-1).gather(-1, targets)
                )
            mixture = torch.logsumexp(torch.stack(log_probs), dim=0) - math.log(2.0)
            total_nll -= mixture.sum().item()
            total_tokens += targets.numel()
    return total_nll / total_tokens


def measure_pair(
    path_a: str | Path,
    path_b: str | Path,
    *,
    alphas: Sequence[float] = ALPHAS,
    ensemble: bool = True,
    device: str = "cuda",
    precision: str = "mp",
    batches: Sequence[torch.Tensor] | None = None,
) -> MeasureRow:
    """Return validation losses of (1 - alpha) * theta_a + alpha * theta_b and the ensemble."""
    import torch
    from model_io import load_model
    from train import evaluate

    model = load_model(path_a, device=device).eval()
    other = load_model(path_b, device=device).eval()
    params: list[torch.Tensor] = list(model.parameters())
    theta_a = [p.detach().clone() for p in params]
    theta_b = [p.detach().clone() for p in other.parameters()]
    if batches is None:
        batches = _val_batches()
    config = SimpleNamespace(precision=precision)

    interpolation: list[float] = []
    row: MeasureRow = {
        "a": str(path_a),
        "b": str(path_b),
        "alphas": list(alphas),
        "interpolation": interpolation,
    }
    with torch.no_grad():
        for alpha in alphas:
            torch._foreach_copy_(params, [torch.lerp(x, y, alpha) for x, y in zip(theta_a, theta_b)])
            interpolation.append(evaluate(model, batches, config, device).item())
        torch._foreach_copy_(params, theta_a)
    if ensemble:
        row["ensemble"] = _ensemble_loss(model, other, batches, device, precision)
    return row


def measure_pairs(
    pairs: Sequence[PairSpec],
    *,
    model_dir: str | Path,
    **kwargs: Unpack[MeasureOptions],
) -> list[MeasureRow]:
    """pairs: list of ((run_a, step_a), (run_b, step_b)); returns one row per pair."""
    rows = []
    for (run_a, step_a), (run_b, step_b) in pairs:
        row = measure_pair(
            checkpoint_path(model_dir, run_a, step_a),
            checkpoint_path(model_dir, run_b, step_b),
            **kwargs,
        )
        row["run_a"] = run_a
        row["step_a"] = step_a
        row["run_b"] = run_b
        row["step_b"] = step_b
        print(json.dumps(row), flush=True)
        rows.append(row)
    return rows


app = modal.App("dl-alchemy-a3-connectivity")


@app.function(image=build_image(), volumes=VOLUME_MOUNTS, gpu="H100", timeout=6 * 60 * 60)
def _measure_pairs_remote(
    pairs: list[PairSpec], kwargs: MeasureOptions
) -> list[MeasureRow]:
    normalized_pairs: list[PairSpec] = [
        ((left[0], left[1]), (right[0], right[1])) for left, right in pairs
    ]
    return measure_pairs(normalized_pairs, model_dir=str(MODAL_MODEL_DIR), **kwargs)


def measure_pairs_on_modal(
    pairs: Sequence[PairSpec],
    **kwargs: Unpack[MeasureOptions],
) -> list[MeasureRow]:
    """Run measure_pairs on one Modal H100 against your Modal checkpoint volume."""
    options: MeasureOptions = {}
    if "alphas" in kwargs:
        options["alphas"] = kwargs["alphas"]
    if "ensemble" in kwargs:
        options["ensemble"] = kwargs["ensemble"]
    if "device" in kwargs:
        options["device"] = kwargs["device"]
    if "precision" in kwargs:
        options["precision"] = kwargs["precision"]
    if "batches" in kwargs:
        options["batches"] = kwargs["batches"]
    with modal.enable_output():
        with app.run(
            name=timestamped_modal_app_name("dl-alchemy-a3-connectivity"),
            environment_name=MODAL_ENVIRONMENT,
        ):
            return _measure_pairs_remote.remote(list(pairs), options)

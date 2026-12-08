"""Problem 4 measurements: one checkpoint's Hessian, and continuations with a projected update.

    from experiments.a3_optimization.hessian_measure import measure, continue_projected
    result = measure(model, extremes=True, families=True, energy=("family", "layer"))
    records = continue_projected("sgdm", 1526, "removed", k=10, steps=300)

measure: every option is independent, so you pay only for what you ask for. Cost is set
by the number of Hessian-vector products, about 2 seconds each on an H100/H200 with the
64-row probe: extremes ~150 products (~5 min), families 6 x 24 (~5 min), each density run
96 (~3 min), energy 4 per block: "family" (6 blocks) ~1 min, "layer" (11) ~1.5 min,
"tensor" (one block per parameter tensor, 91; it sums exactly to the coarser two)
~12 min. Every eigenvalue comes with its residual ||Hu - λu|| / |λ|; report it.

continue_projected (part (c)): every `refresh` steps the top-k eigenvectors of H on the
probe are recomputed with Lanczos and held fixed until the next refresh. At each step
the minibatch gradient g is passed through `transform(g, basis)` before gradient
clipping and the optimizer step. Built-in transforms (ARMS):

    "full"     g                      (the ordinary update)
    "top"      U U^T g                (only the top-k component)
    "removed"  g - U U^T g            (the top-k component removed)

where the rows of `basis` (U^T, shape [k, d]) are orthonormal eigenvectors. Pass your own
function to try something else. Every arm sees the same batches, in the run's own
training order, and the run's own learning-rate schedule (optionally scaled).

Records, one dict per step and per refresh, are returned and, if `log` is given, appended
to that JSONL file as they are produced:
    {"kind": "refresh", "step", "lr", "lambda_max", "top", "residuals",
     "heavy_ball_threshold", "basis_overlap", "probe_loss", "probe_gradient_fraction"}
    {"kind": "step", "step", "lr", "loss", "gradient_norm", "top_fraction",
     "clipped_norm", ["val_loss"]}
"""

from __future__ import annotations

import json
import time
from contextlib import contextmanager
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from typing import cast

import torch

import train as train_module
from experiments.a3_optimization import hessian as hs
from experiments.a3_optimization import hessian_checkpoints as checkpoints
from experiments.a3_optimization.hessian_types import (
    ContinuationRecord,
    ContinuationOptions,
    DensityRun,
    EigenPairs,
    EnergyMeasurement,
    FamilyMeasurement,
    HutchinsonMeasurement,
    MeasureResult,
    RefreshRecord,
    StartRecord,
    StepRecord,
    TensorMeasurement,
)
from lr_schedules import build_scheduler, set_scheduler_to_completed_steps
from train import PermutedBatches, causal_lm_loss
from train import TrainConfig
from utils import create_batches


def measure(
    model: torch.nn.Module,
    *,
    probe: torch.Tensor | None = None,
    extremes: bool = True,
    top_k: int = 5,
    families: bool = True,
    tensors: Sequence[str] = (),
    density_runs: int = 0,
    energy: str | Sequence[str] = (),
    energy_probes: int = 4,
    hutchinson_probes: int = 0,
    lanczos_steps: int = 48,
    bottom_steps: int = 96,
    block_steps: int = 24,
    density_steps: int = 96,
) -> MeasureResult:
    """Measure the Hessian of the probe loss at the model's current weights.

    extremes       top-k and bottom eigenpairs of H, each with its residual and the share
                   of the eigenvector's squared norm in each parameter family.
    families       top eigenvalue of each family's principal block H_bb.
    tensors        parameter names whose own blocks' top eigenvalues to report, along
                   with each tensor's RMS and gradient norm.
    density_runs   number of independent Lanczos runs (Ritz values and quadrature weights)
                   for hessian.density.
    energy         partitions among "family", "layer", "tensor": for each, Hutchinson
                   estimates of ||H_cb||_F^2 for every pair of its blocks, per probe.
    hutchinson_probes  tr(H)/d and tr(H^2)/d samples.
    """
    hs.exact_numerics()
    device = next(model.parameters()).device
    probe = checkpoints.probe(device) if probe is None else probe
    t0 = time.time()
    out: MeasureResult = {"probe_rows": len(probe)}
    with hs.ProbeHessian(model, probe) as H:
        assert H.gradient is not None
        assert H.loss is not None
        out["size"] = H.size
        out["probe_loss"] = H.loss
        out["gradient_norm"] = float(H.gradient.norm())
        out["names"] = H.names
        out["sizes"] = H.sizes
        fam = hs.partition(H.names, H.sizes, hs.family_of)
        if extremes:
            # the bottom end converges more slowly (it sits closer to the bulk)
            for label, fn, k, n in (("top", hs.top_eigenpairs, top_k, lanczos_steps),
                                    ("bottom", hs.bottom_eigenpairs, 1, bottom_steps)):
                values, residuals, vectors = fn(H.hvp, H.size, device, k=k, steps=n)
                summary: EigenPairs = {
                    "values": values,
                    "residuals": residuals,
                    "family_fractions": [hs.block_fractions(u, fam) for u in vectors],
                    "gradient_overlap": [float(u @ H.gradient) for u in vectors],
                }
                if label == "top":
                    out["top"] = summary
                else:
                    out["bottom"] = summary
            out["lambda_max"] = out["top"]["values"][0]
            out["lambda_min"] = out["bottom"]["values"][0]
        if families:
            family_results: dict[str, FamilyMeasurement] = {}
            for name, ranges in fam.items():
                values, residuals, _ = hs.top_eigenpairs(
                    hs.restrict(H.hvp, H.size, ranges), hs.block_size(ranges), device, steps=block_steps)
                family_results[name] = {
                    "lambda_max": values[0],
                    "residual": residuals[0],
                    "size": hs.block_size(ranges),
                }
            out["families"] = family_results
        if tensors:
            by_tensor = hs.partition(H.names, H.sizes, lambda n: n)
            params = dict(zip(H.names, H.params))
            tensor_results: dict[str, TensorMeasurement] = {}
            for name in tensors:
                ranges = by_tensor[name]
                values, residuals, _ = hs.top_eigenpairs(
                    hs.restrict(H.hvp, H.size, ranges), hs.block_size(ranges), device, steps=block_steps)
                tensor_results[name] = {
                    "lambda_max": values[0],
                    "residual": residuals[0],
                    "rms": float(params[name].detach().square().mean().sqrt()),
                    "gradient_norm": float(hs.gather(H.gradient, ranges).norm()),
                }
            out["tensors"] = tensor_results
        if density_runs:
            runs: list[DensityRun] = []
            for seed in range(density_runs):
                run, _ = hs.lanczos(H.hvp, H.size, device, steps=density_steps, seed=100 + seed, k=0)
                runs.append({"iterations": run["iterations"], "ritz": run["ritz"], "weights": run["weights"]})
            out["density_runs"] = runs
        if isinstance(energy, str):
            energy = (energy,)
        if energy:
            energy_results: dict[str, EnergyMeasurement] = {}
            for part in energy:
                label_fn: Callable[[str], str] = {
                    "family": hs.family_of,
                    "layer": hs.layer_of,
                    "tensor": lambda name: name,
                }[part]
                keys, E = hs.block_energy(H.hvp, H.size, hs.partition(H.names, H.sizes, label_fn),
                                          device, probes=energy_probes)
                energy_results[part] = {"blocks": keys, "per_probe": E.tolist()}
            out["energy"] = energy_results
        if hutchinson_probes:
            out["hutchinson"] = cast(
                HutchinsonMeasurement,
                hs.hutchinson(H.hvp, H.size, device, probes=hutchinson_probes),
            )
    out["seconds"] = time.time() - t0
    return out


def measure_checkpoint(
    run: str | Path | TrainConfig,
    step: int = checkpoints.FINAL_STEP,
    device: str | torch.device = "cuda",
    scale: dict[str, float] | None = None,
    extremes: bool = True,
    top_k: int = 5,
    families: bool = True,
    tensors: Sequence[str] = (),
    density_runs: int = 0,
    energy: str | Sequence[str] = (),
    energy_probes: int = 4,
    hutchinson_probes: int = 0,
    lanczos_steps: int = 48,
    bottom_steps: int = 96,
    block_steps: int = 24,
    density_steps: int = 96,
    probe: torch.Tensor | None = None,
) -> MeasureResult:
    """measure() on `step` of `run` (see checkpoints.load), tagged with run, step, tokens.
    scale: optional {parameter name: factor} applied to the weights before measuring."""
    model, _, _ = checkpoints.load(run, step, device)
    with scaled(model, scale or {}):
        result = measure(
            model,
            probe=probe,
            extremes=extremes,
            top_k=top_k,
            families=families,
            tensors=tensors,
            density_runs=density_runs,
            energy=energy,
            energy_probes=energy_probes,
            hutchinson_probes=hutchinson_probes,
            lanczos_steps=lanczos_steps,
            bottom_steps=bottom_steps,
            block_steps=block_steps,
            density_steps=density_steps,
        )
    return {
        "run": str(run),
        "step": step,
        "tokens": step * checkpoints.TOKENS_PER_STEP,
        "scale": scale or {},
        **result,
    }


@contextmanager
def scaled(
    model: torch.nn.Module, factors: dict[str, float]
) -> Generator[torch.nn.Module, None, None]:
    """Temporarily multiply named parameters by constants, e.g.
    `with scaled(model, {"model.norm.weight": 0.25, ...}): measure(model)`.
    The weights are restored exactly on exit (they are copied, not divided back)."""
    params = dict(model.named_parameters())
    saved = {name: params[name].detach().clone() for name in factors}
    try:
        with torch.no_grad():
            for name, c in factors.items():
                params[name].mul_(c)
        yield model
    finally:
        with torch.no_grad():
            for name, value in saved.items():
                params[name].copy_(value)


Transform = Callable[[torch.Tensor, torch.Tensor], torch.Tensor]

ARMS: dict[str, Transform] = {
    "full": lambda g, basis: g,
    "top": lambda g, basis: basis.T @ (basis @ g),
    "removed": lambda g, basis: g - basis.T @ (basis @ g),
}


def continue_projected(
    run: str | Path | TrainConfig,
    step: int,
    transform: str | Transform = "full",
    *,
    k: int = 10,
    steps: int = 300,
    refresh: int = 25,
    lr_scale: float = 1.0,
    reset_momentum: bool = True,
    eval_every: int = 25,
    lanczos_steps: int = 48,
    log: str | Path | None = None,
    device: str | torch.device = "cuda",
) -> list[ContinuationRecord]:
    hs.exact_numerics()
    update_transform = ARMS[transform] if isinstance(transform, str) else transform
    model, optimizer, config = checkpoints.load(run, step, device, optimizer=True)
    assert optimizer is not None
    names, params = hs.trainable(model)
    batches = _training_batches(config)
    scheduler = _scheduler(config, optimizer, len(batches), lr_scale)
    set_scheduler_to_completed_steps(scheduler, step)
    beta = config.beta1 if config.optimizer_name == "sgd" else None
    if reset_momentum:
        for state in optimizer.state.values():
            state.pop("momentum_buffer", None)

    val, probe = checkpoints.validation_rows(config, device), checkpoints.probe(device)
    records: list[ContinuationRecord] = []
    sink = open(log, "a") if log is not None else None

    def record(fields: ContinuationRecord) -> None:
        records.append(fields)
        if sink:
            sink.write(json.dumps(fields) + "\n")
            sink.flush()

    def val_loss() -> float:
        with torch.no_grad(), torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.MATH):
            model.eval()
            losses = [float(causal_lm_loss(model(input_ids=c), c)) for c in val.split(16)]
        return sum(losses) / len(losses)

    start_record: StartRecord = {
        "kind": "start",
        "run": str(run),
        "step": step,
        "k": k,
        "refresh": refresh,
        "lr_scale": lr_scale,
        "reset_momentum": reset_momentum,
        "val_loss": val_loss(),
    }
    record(start_record)
    basis, t0 = None, time.time()
    for i in range(steps):
        lr = scheduler.get_last_lr()[0]
        if i % refresh == 0:
            model.eval()
            with hs.ProbeHessian(model, probe) as H:
                assert H.gradient is not None
                values, residuals, vectors = hs.top_eigenpairs(H.hvp, H.size, device, k=k,
                                                               steps=lanczos_steps, seed=i)
                new = torch.stack(vectors)
                coeff = new @ H.gradient
                refresh_record: RefreshRecord = {
                    "kind": "refresh",
                    "step": step + i,
                    "lr": lr,
                    "lambda_max": values[0],
                    "top": values,
                    "residuals": residuals,
                    "probe_loss": H.loss if H.loss is not None else 0.0,
                    "heavy_ball_threshold": None if beta is None else 2 * (1 + beta) / lr,
                    "basis_overlap": None if basis is None else float((new @ basis.T).square().sum() / k),
                    "probe_gradient_fraction": float(coeff.square().sum() / H.gradient.square().sum()),
                }
                record(refresh_record)
            basis = new
        model.train()
        batch = batches[(step + i) % len(batches)].to(device)
        assert basis is not None
        optimizer.zero_grad(set_to_none=True)
        loss = causal_lm_loss(model(input_ids=batch), batch)
        loss.backward()
        g = hs.flatten([p.grad for p in params], params)
        coeff = basis @ g
        new_g = update_transform(g, basis)
        offset = 0
        for p in params:
            assert p.grad is not None
            p.grad.copy_(new_g[offset:offset + p.numel()].view_as(p))
            offset += p.numel()
        clipped = (float(torch.nn.utils.clip_grad_norm_(params, config.grad_norm))
                   if config.grad_norm is not None else None)
        optimizer.step()
        scheduler.step()
        fields: StepRecord = {
            "kind": "step",
            "step": step + i + 1,
            "lr": lr,
            "loss": float(loss),
            "gradient_norm": float(g.norm()),
            "clipped_norm": clipped,
            "top_fraction": float(coeff.square().sum() / g.square().sum().clamp_min(1e-30)),
        }
        if (i + 1) % eval_every == 0 or i + 1 == steps:
            fields["val_loss"] = val_loss()
            fields["seconds"] = time.time() - t0
            print(json.dumps({k: fields[k] for k in ("step", "loss", "val_loss", "top_fraction")}), flush=True)
        record(fields)
    if sink:
        sink.close()
    return records


def _training_batches(config: TrainConfig) -> Sequence[torch.Tensor]:
    """The run's training batches in its training order (as in train.train), one full
    batch per step."""
    data, _ = train_module.load_train_and_val_datasets(config)
    data = train_module.select_train_sequences(data, config)
    if config.data_seed is not None:
        data = data.shuffle(seed=config.data_seed)
    batches = cast(Sequence[torch.Tensor], create_batches(data, config.batch_size))
    if config.batch_order_seed is not None:
        if config.num_micro_batches != 1:
            raise ValueError("Continuations of runs with micro-batches and batch_order_seed "
                             "are not supported.")
        batches = cast(Sequence[torch.Tensor], PermutedBatches(batches, config.batch_order_seed))
    return batches


def _scheduler(
    config: TrainConfig,
    optimizer: torch.optim.Optimizer,
    steps_per_epoch: int,
    lr_scale: float,
) -> torch.optim.lr_scheduler._LRScheduler:
    """The run's learning-rate schedule (as in train.train), with the peak scaled."""
    total = int(config.num_epochs * steps_per_epoch)
    warmup = (config.warmup_steps if config.warmup_steps is not None
              else int(total * config.warmup_percent))
    scheduler = build_scheduler(
        optimizer,
        lr_schedule=config.lr_schedule,
        warmup_steps=warmup,
        total_steps=total,
        min_lr_ratio=config.min_lr_ratio,
        lr_dip=config.lr_dip,
    )
    for s in (scheduler, getattr(scheduler, "base_scheduler", None)):
        if s is not None:
            s.base_lrs = [lr * lr_scale for lr in s.base_lrs]
    return scheduler

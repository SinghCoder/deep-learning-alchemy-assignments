"""Small single-GPU A6 loop. Local and Modal runs call exactly this function."""

from dataclasses import asdict
from pathlib import Path
from typing import ContextManager
from numpy.typing import NDArray
from torch import Tensor
from torch.nn import Module
from ._types import TokenArray, TrainingPoint
import json
import math
import numpy as np
import torch
from torch.nn import functional as F
from optimizers import build_masked_weight_decay_parameter_groups
from . import models, optimizers
from .common import Config, data


def autocast(device: str | torch.device) -> ContextManager[None]:
    device = torch.device(device)
    return torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == 'cuda')


def nll(logits: Tensor, ids: Tensor) -> Tensor:
    return F.cross_entropy(
        logits[:, :-1].float().reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1)
    )


@torch.no_grad()
def evaluate(model: Module, rows: TokenArray, batch: int = 8, device: str = 'cuda', predictions: NDArray[np.float32] | None = None) -> float:
    model.eval()
    losses = []
    for start in range(0, len(rows), batch):
        ids = torch.as_tensor(
            np.array(rows[start : start + batch]), dtype=torch.long, device=device
        )
        with autocast(device):
            logits = model(ids).float()
        chunk = (
            F.cross_entropy(
                logits[:, :-1].reshape(-1, logits.shape[-1]),
                ids[:, 1:].reshape(-1),
                reduction='none',
            )
            .reshape(len(ids), -1)
            .mean(1)
        )
        if not torch.isfinite(chunk).all():
            raise FloatingPointError('Nonfinite validation loss')
        losses.extend(chunk.cpu().tolist())
        if predictions is not None:
            predictions[start : start + len(ids)] = logits[:, :-1].cpu().numpy()
    return float(np.mean(losses))


def train(config: Config, *, root: str | Path | None = None, output: str | Path | None = None, device: str = 'cuda') -> list[TrainingPoint]:
    c = config
    if c.schedule not in ('linear', 'constant') or c.epochs < 1 or c.batch < 1 or c.micro_batch < 1:
        raise ValueError('Use linear/constant schedules, positive epochs and batch sizes.')
    train_rows, val = data(c, root)
    torch.set_num_threads(4)
    model = models.build(c, root).to(device)
    optimizer = optimizers.build(model, c)
    rates = [g['lr'] for g in optimizer.param_groups]
    decay = build_masked_weight_decay_parameter_groups(model, c.wd)[0]['params']
    initial = (
        {id(p): p.detach().clone() for p in decay}
        if c.adaptation == 'toward_initialization'
        else {}
    )
    order = np.random.default_rng(c.data_seed).permutation(len(train_rows))
    per_epoch = math.ceil(len(train_rows) / c.batch)
    total = per_epoch * c.epochs
    warmup = min(math.ceil(4800 / c.batch), total - 1)
    if output is None:
        from utils import MODEL_DIR

        output = Path(MODEL_DIR) / 'a6' / c.name
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output / 'model.pt').exists():
        raise FileExistsError('Choose a new run name/output directory.')
    history: list[TrainingPoint] = []
    for step in range(total):
        # Native schedule semantics: step0 LR0, common 4,800-sequence warmup.
        if warmup and step < warmup:
            multiplier = step / warmup
        elif c.schedule == 'constant':
            multiplier = 1.0
        else:
            multiplier = max(0.0, (total - step) / (total - warmup))
        for g, rate in zip(optimizer.param_groups, rates):
            g['lr'] = rate * multiplier
        start = (step % per_epoch) * c.batch
        rows = train_rows[order[start : start + c.batch]]
        model.train()

        def backward() -> None:
            for offset in range(0, len(rows), c.micro_batch):
                ids = torch.as_tensor(
                    np.array(rows[offset : offset + c.micro_batch]), dtype=torch.long, device=device
                )
                with autocast(device):
                    logits = model(ids)
                    loss = nll(logits, ids)
                    auxiliary_loss = getattr(model, 'auxiliary_loss', None)
                    if callable(auxiliary_loss):
                        loss = loss + auxiliary_loss()
                    loss = loss * len(ids) / len(rows)
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite training loss')
                loss.backward()

        optimizer.zero_grad(set_to_none=True)
        rng = (
            torch.cuda.get_rng_state() if str(device).startswith('cuda') else torch.get_rng_state()
        )
        backward()
        if c.optimizer == 'sam':
            sam_params: list[Tensor] = []
            sam_gradients: list[Tensor] = []
            for candidate in model.parameters():
                candidate_grad = candidate.grad
                if candidate_grad is None:
                    continue
                sam_params.append(candidate)
                sam_gradients.append(candidate_grad)
            norm = torch.stack([grad_value.float().norm() for grad_value in sam_gradients]).norm()
            saved = [parameter_value.detach().clone() for parameter_value in sam_params]
            with torch.no_grad():
                for target_param, grad_value in zip(sam_params, sam_gradients):
                    target_param.add_(grad_value, alpha=float(c.rho / (norm + 1e-12)))
            optimizer.zero_grad(set_to_none=True)
            if str(device).startswith('cuda'):
                torch.cuda.set_rng_state(rng)
            else:
                torch.set_rng_state(rng)
            try:
                backward()
            finally:
                with torch.no_grad():
                    for target_param, value in zip(sam_params, saved):
                        target_param.copy_(value)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
        if initial:
            with torch.no_grad():
                for p in decay:
                    p.add_(p - initial[id(p)], alpha=-optimizer.param_groups[0]['lr'] * c.wd)
        optimizer.step()
        finish_step = getattr(model, 'finish_step', None)
        if callable(finish_step):
            finish_step()
        if (step + 1) % max(1, total // 16) == 0 or step + 1 == total:
            point: TrainingPoint = dict(
                step=step + 1,
                epochs=(step + 1) / per_epoch,
                validation_nll=evaluate(model, val, device=device),
            )
            history.append(point)
            (output / 'history.json').write_text(json.dumps(history, indent=2) + '\n')
            print(point, flush=True)
    torch.save(dict(model=model.cpu().state_dict(), config=asdict(c)), output / 'model.pt')
    (output / 'config.json').write_text(json.dumps(asdict(c), indent=2) + '\n')
    return history


def run(config: Config) -> list[TrainingPoint]:
    from modal_utils import MODAL_MODEL_DIR, user_volume

    try:
        return train(config, output=Path(MODAL_MODEL_DIR) / 'a6' / config.name)
    finally:
        user_volume.commit()


def launch(config: Config, gpu: str = 'H100') -> str:
    import modal
    from modal_utils import app, build_image, VOLUME_MOUNTS, MODAL_ENVIRONMENT

    remote = app.function(
        image=build_image(), volumes=VOLUME_MOUNTS, gpu=gpu, cpu=4, memory=32768, timeout=24 * 3600
    )(run)
    with modal.enable_output(), app.run(environment_name=MODAL_ENVIRONMENT, detach=True):
        call = remote.spawn(config)
        print('Modal call:', call.object_id)
        return call.object_id

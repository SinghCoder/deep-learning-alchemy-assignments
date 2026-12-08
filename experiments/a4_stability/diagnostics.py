"""Fixed-input depth/time probes for separate checkpoint analysis.

profile(model, tokens) returns full/final-token gradients on the same inputs.
Depth entries are actual branch inputs, followed by the final stream. Branch
ratios use raw F(N(x)) before depth gates/mixing. Temporal entries retain the
real h_t nodes before stacking: gradients of a plotting-only stack are different.
"""
from __future__ import annotations

import json
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Protocol, TypedDict, cast

import torch
from torch import Tensor, nn
from torch.utils.hooks import RemovableHandle
from json_types import JSONValue
from torch.nn import functional as F
from .p1_transformer_depth import Attention
from .p2_rnn_depth import Recurrent


class ProbeModel(Protocol):
    """Model surface consumed by the fixed-input diagnostics."""

    # PyTorch training state is restored after the probe.
    training: bool

    # Final normalization output anchors the final depth measurement.
    output_norm: nn.Module

    def __call__(self, input_ids: Tensor, **context: Tensor) -> Tensor: ...

    def parameters(self, recurse: bool = True) -> Iterator[nn.Parameter]: ...

    def modules(self) -> Iterator[nn.Module]: ...

    def named_modules(self, prefix: str = "", remove_duplicate: bool = True) -> Iterator[tuple[str, nn.Module]]: ...

    def branches(self) -> list[nn.Module]: ...

    def zero_grad(self, set_to_none: bool = True) -> None: ...

    def eval(self) -> ProbeModel: ...

    def train(self, mode: bool = True) -> ProbeModel: ...


class DepthRow(TypedDict, total=False):
    """Activation and gradient measurements for one depth boundary."""

    # RMS of the boundary activation.
    activation_rms: float

    # RMS of the gradient at the same boundary.
    gradient_rms: float

    # Raw residual branch output RMS divided by input activation RMS.
    raw_branch_input_ratio: float

    # Mean cosine similarity with the preceding residual stream.
    adjacent_cosine: float


class AttentionSummary(TypedDict):
    """Attention mass summaries averaged over selected query positions."""

    # Query positions sampled from the sequence.
    query_positions: list[int]

    # Mean probability assigned to the first key at each head.
    first_mass: list[float]

    # Mean probability assigned to the query's own key at each head.
    self_mass: list[float]

    # First/self probabilities under a uniform causal distribution.
    uniform_first_self: list[float]

    # Mean attention-weighted distance between query and key positions.
    mean_lag: list[float]


class ObjectiveStats(TypedDict):
    """Scalar and per-layer diagnostics for one loss objective."""

    # Cross-entropy for the selected full or last-token objective.
    loss: float

    # Activation and gradient measurements at depth boundaries.
    depth: list[DepthRow]

    # Hidden-state RMS by recurrent layer and time step.
    hidden_rms: list[list[float]]

    # Hidden-state gradient RMS by recurrent layer and time step.
    hidden_gradient_rms: list[list[float]]

    # Fraction of hidden values whose absolute magnitude exceeds 0.95.
    fraction_abs_gt_095: list[list[float]]


class A4Results(TypedDict, total=False):
    """JSON-compatible document produced by a completed A4 probe."""

    # Statistics when every next-token target contributes to loss.
    full: ObjectiveStats

    # Statistics when only the final target contributes to loss.
    last: ObjectiveStats

    # Attention summaries from the final-token objective.
    attention: dict[str, AttentionSummary]

    # Mean routing weights captured from softmax layers.
    routing: dict[str, list[float]]

    # Temporal hidden-state cosine similarity at selected lags.
    temporal_cosine: list[dict[str, float]]

    # Per-token loss increase after removing preceding context.
    context_loss_increase: dict[str, list[float]]


def rms(x: Tensor | None) -> float:
    return 0. if x is None else x.detach().double().square().mean().sqrt().item()


def attention_summary(q: Tensor, k: Tensor) -> AttentionSummary:
    k = k.repeat_interleave(q.shape[1]//k.shape[1], 1)
    length = q.shape[-2]
    query = torch.linspace(min(1, length-1), length-1, min(32, max(1, length-1)), device=q.device).long().unique()
    keys = torch.arange(length, device=q.device)
    scores = q[:, :, query].float() @ k.float().transpose(-1, -2) / math.sqrt(q.shape[-1])
    p = scores.masked_fill(keys[None] > query[:, None], -torch.inf).softmax(-1)
    self_mass = p.gather(-1, query[None, None, :, None].expand(*p.shape[:-1], 1)).squeeze(-1)
    return dict(query_positions=query.tolist(), first_mass=p[..., 0].mean(0).tolist(),
                self_mass=self_mass.mean(0).tolist(), uniform_first_self=(1/(query.float()+1)).tolist(),
                mean_lag=(p*(query[:, None]-keys[None])).sum(-1).mean(0).tolist())


def profile(model: nn.Module, tokens: Tensor) -> A4Results:
    """FP32 weights (the default precision='mp'), unpadded sequences, full BPTT."""
    probe = cast(ProbeModel, model)
    if next(probe.parameters()).dtype != torch.float32:
        raise ValueError("Use precision='mp' or 'fp32' for FP32 diagnostic probes.")
    training = probe.training
    sequences = [m for m in probe.modules() if isinstance(m, Recurrent)]
    flags = [m.record_states for m in sequences]
    probe.eval()
    for m in sequences:
        m.record_states = True
    result: A4Results = {}
    handles: list[RemovableHandle] = []
    inputs: dict[int, Tensor] = {}
    updates: dict[int, Tensor] = {}
    final: list[Tensor] = []
    qk: dict[str, dict[str, Tensor]] = {}
    routes: dict[str, list[float]] = {}

    def remember(tensor: Tensor) -> Tensor:
        if tensor.requires_grad:
            tensor.retain_grad()
        return tensor

    for j, branch in enumerate(probe.branches()):
        def before(module: nn.Module, args: tuple[Tensor, ...], j: int=j) -> None:
            inputs[j] = remember(args[0])
        def after(module: nn.Module, args: tuple[Tensor, ...], output: Tensor, j: int=j) -> None:
            updates[j] = output
        handles.append(branch.register_forward_pre_hook(before))
        handles.append(getattr(branch, 'operation', branch).register_forward_hook(after))
    handles.append(probe.output_norm.register_forward_pre_hook(lambda m, a: final.append(remember(a[0]))))
    for name, module in probe.named_modules():
        if isinstance(module, Attention):
            qk[name] = {}
            for label, norm in [('q', module.q_norm), ('k', module.k_norm)]:
                def capture(module: nn.Module, args: tuple[Tensor, ...], output: Tensor, name: str=name, label: str=label) -> None:
                    qk[name][label] = output.detach()
                handles.append(norm.register_forward_hook(capture))
        if isinstance(module, nn.Softmax):
            def route(module: nn.Module, args: tuple[Tensor, ...], output: Tensor, name: str=name) -> None:
                routes[name] = output.detach().mean((1, 2)).tolist()
            handles.append(module.register_forward_hook(route))
    try:
        with torch.enable_grad(), torch.autocast(tokens.device.type, enabled=False):
            for objective in ('full', 'last'):
                inputs.clear(); updates.clear(); final.clear()
                probe.zero_grad(set_to_none=True)
                logits = probe(tokens[:, :-1])
                loss = (F.cross_entropy(logits[:, -1].float(), tokens[:, -1]) if objective == 'last' else
                        F.cross_entropy(logits.flatten(0, 1).float(), tokens[:, 1:].flatten()))
                loss.backward()
                stream = [inputs[j] for j in sorted(inputs)] + [final[-1]]
                depth = []
                for j, x in enumerate(stream):
                    row: DepthRow = dict(activation_rms=rms(x), gradient_rms=rms(x.grad))
                    if j in updates:
                        row['raw_branch_input_ratio'] = rms(updates[j])/max(rms(x), 1e-30)
                    if j:
                        row['adjacent_cosine'] = F.cosine_similarity(stream[j-1].detach().float(), x.detach().float(), dim=-1).mean().item()
                    depth.append(row)
                result[objective] = dict(loss=loss.item(), depth=depth,
                    hidden_rms=[[rms(h) for h in m.states] for m in sequences],
                    hidden_gradient_rms=[[rms(h.grad) for h in m.states] for m in sequences],
                    fraction_abs_gt_095=[[h.detach().abs().gt(.95).float().mean().item() for h in m.states] for m in sequences])
                if objective == 'last':
                    result['attention'] = {name:attention_summary(v['q'],v['k']) for name,v in qk.items()}
                    result['routing'] = dict(routes)
                    temporal_cosine: list[dict[str, float]] = []
                    result['temporal_cosine'] = temporal_cosine
                    for m in sequences:
                        h = torch.stack([state.detach() for state in m.states], 1).float()
                        temporal_cosine.append({str(lag):F.cosine_similarity(h[:, lag:], h[:, :-lag], dim=-1).mean().item()
                                                for lag in (1, 4, 16, 64) if lag < h.shape[1]})
    finally:
        for handle in handles:
            handle.remove()
        for m, flag in zip(sequences, flags):
            m.record_states, m.states = flag, []
        probe.zero_grad(set_to_none=True)
        probe.train(training)
    return result


@torch.no_grad()
def context_loss(model: nn.Module, tokens: Tensor, keep: int, preserve_first: bool=True) -> Tensor:
    """Per-target losses for paired context tests; reset state, preserve positions.

    keep counts recent input tokens. preserve_first separately restores the
    original first/BOS token. Compare each result with keep=tokens.shape[1]-1.
    """
    length = tokens.shape[1]-1
    if not 1 <= keep <= length:
        raise ValueError(f'keep must be between 1 and {length}')
    positions = torch.arange(length-keep, length, device=tokens.device)
    if preserve_first and keep < length:
        positions = torch.cat((positions.new_zeros(1), positions))
    probe = cast(ProbeModel, model)
    training = probe.training
    probe.eval()
    try:
        logits = probe(tokens[:, positions], position_ids=positions[None])
        return F.cross_entropy(logits[:, -1].float(), tokens[:, -1], reduction='none')
    finally:
        probe.train(training)


def save(path: Path, value: object) -> None:
    def clean(x: object) -> JSONValue:
        if isinstance(x, dict):
            return {k:clean(v) for k,v in x.items()}
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, float) and not math.isfinite(x):
            return None
        if x is None or isinstance(x, (bool, int, float, str)):
            return x
        raise TypeError(f"Cannot serialize {type(x).__name__} as JSON.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(clean(value), indent=2, allow_nan=False)+'\n')

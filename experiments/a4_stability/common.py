"""Use the native training recipe; measure detailed diagnostics afterwards."""
from typing import Any, ClassVar, Protocol, TypedDict, cast
from dataclasses import replace
import sys

from model_config import MODEL_CONFIGS
from model_config import LMConfig
from torch import Tensor
from train import TrainConfig


class A4Model(Protocol):
    """Class-level metadata used to assemble the common training recipe."""

    # Stable short name used for checkpoint configuration.
    model_name: ClassVar[str]

    # Number of repeated layers in this model variant.
    num_layers: ClassVar[int]

    # Whether query/key normalization is enabled by default.
    use_qk_norm: ClassVar[bool]


class LayerContext(TypedDict, total=False):
    """Optional tensor context shared across attention and recurrent layers."""

    # Token positions supplied to positional embeddings or recurrent layers.
    position_ids: Tensor | None

    # Precomputed rotary cosine and sine tensors for attention blocks.
    position_embeddings: tuple[Tensor, Tensor]

    # Padding/causal mask supplied to attention blocks.
    attention_mask: Tensor | None


def training_config(
    model: type[A4Model],
    lr: float = .003,
    *,
    problem: int,
    **overrides: object,
) -> TrainConfig:
    module = model.__module__
    if module == '__main__':
        spec = sys.modules[module].__spec__
        if spec is not None:
            module = spec.name
    architecture = replace(MODEL_CONFIGS['d8'], name=model.model_name,
                           num_hidden_layers=model.num_layers)
    config = TrainConfig(
        model_config=architecture, model_builder=f'{module}:{model.__qualname__}',
        learning_rate=lr, torch_compile_mode='default',
        qk_norm=getattr(model, 'use_qk_norm', True),
        run_name_suffix=f'a4-{model.__name__}',
        wandb_tags=('a4', f'p{problem}', model.__name__))
    # Overrides are an open-ended dataclass keyword API by design.
    return replace(config, **cast(Any, overrides))

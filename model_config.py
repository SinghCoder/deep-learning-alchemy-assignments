from dataclasses import asdict, dataclass
from typing import TypedDict, cast

import torch


# mp = mixed precision. pytorch decides which operations to run in fp32 vs bf16.
VALID_PRECISIONS = {"fp32", "bf16", "mp"}
# tokenizer size.
DEFAULT_VOCAB_SIZE = 4096
DEFAULT_CONTEXT_LENGTH = 1024
# ?? there's no reason to set this value unless they actually train for long context as well.
# have raised https://github.com/deep-learning-alchemy/assignments/issues/2 asking for a clarification
# from the authors.
DEFAULT_MAX_POSITION_EMBEDDINGS = 131_072
# Allowed depths of transformers - 4 to 18.
DEPTHS = range(4, 19)


class _RequiredLMConfigData(TypedDict):
    """Required serialized language-model shape fields."""

    # Stable identifier such as d8.
    name: str
    # Number of distinct token IDs.
    vocab_size: int
    # Maximum tokens processed per sequence.
    context_length: int
    # Residual stream width.
    hidden_size: int
    # Feed-forward network width.
    intermediate_size: int
    # Number of transformer blocks.
    num_hidden_layers: int
    # Number of query heads per block.
    num_attention_heads: int
    # Number of shared key/value heads per block.
    num_key_value_heads: int


class LMConfigData(_RequiredLMConfigData, total=False):
    """Serialized LMConfig fields; optional keys retain constructor defaults."""

    # Width of each attention head.
    head_dim: int
    # Maximum rotary position supported by the model.
    max_position_embeddings: int


@dataclass(frozen=True)
class LMConfig:
    name: str
    vocab_size: int
    context_length: int
    # model dimension.
    hidden_size: int
    # ffn size.
    intermediate_size: int
    # how deep is the model / # of transformer blocks.
    num_hidden_layers: int
    num_attention_heads: int
    # in case it's GQA/MQA, it could be diff from num_attention_heads.
    num_key_value_heads: int
    head_dim: int = 64
    max_position_embeddings: int = DEFAULT_MAX_POSITION_EMBEDDINGS

    def __post_init__(self) -> None:
        if self.hidden_size != self.num_attention_heads * self.head_dim:
            raise ValueError(
                "hidden_size must equal num_attention_heads * head_dim: "
                f"{self.hidden_size} != {self.num_attention_heads} * {self.head_dim}"
            )
        # every kv pair serving equal groups of q pairs here.
        # ideally speaking, it need not be equal number groups, precedents exist
        # where researchers have done diff # of kv heads across q heads.
        # but we r here doing standard thing of equal sized groups.
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError(
                "num_attention_heads must be divisible by num_key_value_heads: "
                f"{self.num_attention_heads} % {self.num_key_value_heads}"
            )
        if self.context_length > self.max_position_embeddings:
            raise ValueError(
                "context_length cannot exceed max_position_embeddings: "
                f"{self.context_length} > {self.max_position_embeddings}"
            )

    def to_dict(self) -> LMConfigData:
        return cast(LMConfigData, asdict(self))

    @classmethod
    def from_dict(cls, data: LMConfigData) -> "LMConfig":
        return cls(
            name=data["name"],
            vocab_size=data["vocab_size"],
            context_length=data["context_length"],
            hidden_size=data["hidden_size"],
            intermediate_size=data["intermediate_size"],
            num_hidden_layers=data["num_hidden_layers"],
            num_attention_heads=data["num_attention_heads"],
            num_key_value_heads=data["num_key_value_heads"],
            head_dim=data.get("head_dim", 64),
            max_position_embeddings=data.get(
                "max_position_embeddings", DEFAULT_MAX_POSITION_EMBEDDINGS
            ),
        )


def model_dtype_for_precision(precision: str) -> torch.dtype:
    validate_precision(precision)
    if precision == "bf16":
        return torch.bfloat16
    return torch.float32


def validate_precision(precision: str) -> None:
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Invalid precision={precision!r}. Expected one of {sorted(VALID_PRECISIONS)}."
        )


def depth_model_config(
    depth: int,
    vocab_size: int = DEFAULT_VOCAB_SIZE,
    context_length: int = DEFAULT_CONTEXT_LENGTH,
) -> LMConfig:
    # width/depth ratio is fixed at 64 here.
    hidden_size = 64 * depth
    head_dim = 64
    return LMConfig(
        name=f"d{depth}",
        vocab_size=vocab_size,
        context_length=context_length,
        hidden_size=hidden_size,
        # Llama model family 3.1 has the same 3.5x factor for ffn dimensions.
        intermediate_size=int(hidden_size * 3.5),
        num_hidden_layers=depth,
        num_attention_heads=hidden_size // head_dim,
        num_key_value_heads=hidden_size // head_dim,
        head_dim=head_dim,
    )


MODEL_CONFIGS = {f"d{depth}": depth_model_config(depth) for depth in DEPTHS}


def resolve_model_config(
    model_name: str | None = None,
    model_config: LMConfig | None = None,
) -> LMConfig:
    if model_config is not None:
        return model_config
    if model_name is None:
        raise ValueError("Either model_name or model_config must be provided.")
    if model_name not in MODEL_CONFIGS:
        raise ValueError(f"Unknown model_name={model_name!r}. Expected {sorted(MODEL_CONFIGS)}.")
    return MODEL_CONFIGS[model_name]

"""Problem 4: edit the temporal update, keeping the modern RNN's depth stack.

    uv run python -m experiments.a4_stability.p4_recurrent_updates

z is the fraction of NEW information, following the handout. Reset is applied
BEFORE the candidate's recurrent projection; torch.nn.GRU uses a different form.
"""
from torch import Tensor
from model_config import LMConfig
import torch
from torch import nn
from .p2_rnn_depth import TanhCell, ModernRNN


class Gate(nn.Module):
    def __init__(self, config: LMConfig) -> None:
        super().__init__()
        self.input = nn.Linear(config.hidden_size, config.hidden_size)
        self.hidden = nn.Linear(config.hidden_size, config.hidden_size)

    def project(self, x: Tensor) -> Tensor:
        return self.input(x)

    def forward(self, projected: Tensor, h: Tensor) -> Tensor:
        return (projected + self.hidden(h)).sigmoid()


class GRUCell(TanhCell):
    def __init__(self, config: LMConfig) -> None:
        super().__init__(config)
        self.reset = self.make_reset(config)
        self.update = self.make_update(config)

    def make_reset(self, config: LMConfig) -> Gate:
        return Gate(config)

    def make_update(self, config: LMConfig) -> Gate:
        return Gate(config)

    def project(self, x: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return self.input(x), self.reset.project(x), self.update.project(x)

    def step(self, projected: tuple[Tensor, ...], h: Tensor) -> Tensor:
        candidate_input, reset_input, update_input = projected
        r, z = self.reset(reset_input, h), self.update(update_input, h)
        candidate = torch.tanh(candidate_input + self.hidden(r*h))
        return self.combine(h, candidate, z)

    def combine(self, h: Tensor, candidate: Tensor, z: Tensor) -> Tensor:
        return (1-z)*h + z*candidate


class GRU(ModernRNN):
    cell_type = GRUCell


# TODO: subclass TanhCell or GRUCell, implement step(projected, h), and select
# it through a ModernRNN subclass's cell_type. Carry only h across time.
MODELS: dict[str, type[nn.Module]] = dict(gru=GRU, tanh=ModernRNN)


if __name__ == "__main__":
    from .sweeps import launch_one
    launch_one('gru')  # Edit the variant and LR here.

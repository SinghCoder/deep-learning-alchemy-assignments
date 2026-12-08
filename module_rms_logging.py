"""Log per-module and global RMS at AFTER_BACKWARD on steps 0, 100, ... .

Global activation RMS pools leaf-module outputs, weighted by element count.
Parameter-free leaves (e.g. rotary embeddings, whose outputs are constant
position tables) are skipped. Global parameter/gradient RMS pools unique model
parameters. Module parameter metrics include directly owned parameters only;
gradients are measured pre-clip.

Enable with MetricLogger(AFTER_BACKWARD, log_module_rms) in
TrainConfig.metric_loggers (requires wandb_online=True).
"""

from collections.abc import Iterable

import torch

from metric_logging import LoggerContext


class ModuleRMSLogger:
    """Collect activation, parameter, and gradient RMS samples.

    Attributes:
        every: Interval in optimizer steps between emissions.
        handles: Forward hooks installed on model modules.
        samples: Per-metric squared sums paired with element counts.
        capture: Whether hooks should record the current forward pass.
    """

    def __init__(self, every: int = 100) -> None:
        self.every = every
        self.handles: list[torch.utils.hooks.RemovableHandle] = []
        self.samples: dict[str, list[tuple[torch.Tensor, int]]] = {}
        self.capture: bool = False

    def setup(self, ctx: LoggerContext) -> None:
        self.close()
        self.capture = ctx.step % self.every == 0
        for name, module in ctx.model.named_modules():
            is_leaf = not any(module.children())
            if is_leaf and next(module.parameters(recurse=False), None) is None:
                continue  # e.g. rotary embeddings

            def hook(
                module: torch.nn.Module,
                inputs: tuple[object, ...],
                output: object,
                name: str = name or "root",
                is_leaf: bool = is_leaf,
            ) -> None:
                if self.capture and module.training:
                    outputs = output if isinstance(output, (tuple, list)) else (output,)
                    samples = self.record(f"rms/{name}/activation", outputs)
                    if is_leaf:
                        self.samples.setdefault("rms/global/activation", []).extend(samples)

            self.handles.append(module.register_forward_hook(hook))

    def record(
        self, key: str, tensors: Iterable[object]
    ) -> list[tuple[torch.Tensor, int]]:
        samples = [
            (tensor.detach().float().square().sum(), tensor.numel())
            for tensor in tensors
            if isinstance(tensor, torch.Tensor) and tensor.numel()
        ]
        if samples:
            self.samples.setdefault(key, []).extend(samples)
        return samples

    def __call__(self, ctx: LoggerContext) -> dict[str, torch.Tensor]:
        # Arm hooks for the next optimizer step, including all its microbatches.
        self.capture = (ctx.step + 1) % self.every == 0
        if ctx.step % self.every:
            return {}

        for name, module in ctx.model.named_modules():
            params = list(module.parameters(recurse=False))
            prefix = f"rms/{name or 'root'}"
            self.record(f"{prefix}/parameter", params)
            self.record(f"{prefix}/gradient", [p.grad for p in params])

        params = list(ctx.model.parameters())
        self.record("rms/global/parameter", params)
        self.record("rms/global/gradient", [p.grad for p in params])
        stats: dict[str, torch.Tensor] = {
            key: torch.stack([sample for sample, _ in samples]).sum() / sum(
                count for _, count in samples
            )
            for key, samples in self.samples.items()
        }
        stats = {key: value.sqrt() for key, value in stats.items()}
        self.samples.clear()
        return stats

    def close(self) -> None:
        for handle in self.handles:
            handle.remove()
        self.handles.clear()
        self.samples.clear()
        self.capture = False


log_module_rms = ModuleRMSLogger(every=100)
setattr(log_module_rms, "__name__", "log_module_rms")
setattr(log_module_rms, "__qualname__", "log_module_rms")

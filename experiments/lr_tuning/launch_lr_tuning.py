from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from train import TrainConfig

EXPERIMENT_KEY = "lr-tuning-v1"
LEARNING_RATES = (1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2)


def build_runs() -> list[TrainConfig]:
    from train import TrainConfig

    return [
        TrainConfig(
            learning_rate=learning_rate,
            run_name_suffix=EXPERIMENT_KEY,
            wandb_tags=(EXPERIMENT_KEY,),
        )
        for learning_rate in LEARNING_RATES
    ]


def main() -> None:
    from modal_train import launch_training_jobs

    launch_training_jobs(build_runs())


if __name__ == "__main__":
    main()

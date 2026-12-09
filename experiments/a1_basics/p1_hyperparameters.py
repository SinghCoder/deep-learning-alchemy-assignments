from dataclasses import replace

from modal_train import launch_training_jobs
from train import TrainConfig


LEARNING_RATES = (3e-4, 1e-3, 3e-3, 1e-2)
OPTIMIZERS = ("adamw", "sgd")
LR_SCHEDULERS = ("linear", "cos", "constant", "wsd0.2")
EXPERIMENT_KEY = "optimizer-hyperparams-sweep-v1"


OPTIMIZER_RUNS = [
    TrainConfig(
        run_name_suffix=EXPERIMENT_KEY,
        wandb_tags=(EXPERIMENT_KEY,),
    ),
]

for learning_rate in LEARNING_RATES:
    for optimizer in OPTIMIZERS:
        for lr_scheduler in LR_SCHEDULERS:
            OPTIMIZER_RUNS.append(
                TrainConfig(
                    learning_rate=learning_rate,
                    optimizer_name=optimizer,
                    lr_schedule=lr_scheduler,
                    run_name_suffix=EXPERIMENT_KEY,
                    wandb_tags=(EXPERIMENT_KEY,),
                )
            )


SINGLE_VARIABLE_KEY = "single-variable-hyperparams-sweep-v1"
WARMUP_FRACTIONS = (0.0, 0.001, 0.01, 0.03, 0.1)
BATCH_SIZES = (16, 32, 64, 128, 256)
WEIGHT_DECAYS = (0.0, 0.01, 0.03, 0.1, 0.3)

BASELINE = TrainConfig(
    run_name_suffix=SINGLE_VARIABLE_KEY,
    wandb_tags=(SINGLE_VARIABLE_KEY,),
)

# Share one fresh baseline across all three axes; retain the token budget.
RUNS = [BASELINE]
RUNS.extend(
    replace(BASELINE, warmup_percent=value)
    for value in WARMUP_FRACTIONS
    if value != BASELINE.warmup_percent
)
RUNS.extend(
    replace(BASELINE, batch_size=value)
    for value in BATCH_SIZES
    if value != BASELINE.batch_size
)
RUNS.extend(
    replace(BASELINE, weight_decay=value)
    for value in WEIGHT_DECAYS
    if value != BASELINE.weight_decay
)


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()

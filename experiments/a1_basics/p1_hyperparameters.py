from modal_train import launch_training_jobs
from train import TrainConfig


# TODO: Design individual sweeps, paired sweeps, and scheduler comparisons.
LEARNING_RATES = (3e-4, 1e-3, 3e-3, 1e-2)
OPTIMIZERS = ("adamw", "sgd")
LR_SCHEDULERS = ("linear", "cos", "constant", "wsd0.2")
EXPERIMENT_KEY = "optimizer-hyperparams-sweep-v1"


RUNS = [
    TrainConfig(
        run_name_suffix=EXPERIMENT_KEY,
        wandb_tags=(EXPERIMENT_KEY,),
    ),
]

for learning_rate in LEARNING_RATES:
    for optimizer in OPTIMIZERS:
        for lr_scheduler in LR_SCHEDULERS:
            RUNS.append(
                TrainConfig(
                    learning_rate=learning_rate,
                    optimizer_name=optimizer,
                    lr_schedule=lr_scheduler,
                    run_name_suffix=EXPERIMENT_KEY,
                    wandb_tags=(EXPERIMENT_KEY,),
                )
            )


def main() -> None:
    launch_training_jobs(RUNS)


if __name__ == "__main__":
    main()

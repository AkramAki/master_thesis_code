"""MLflow run metadata and deferred logger setup after dataset validation."""

from copy import deepcopy
import json
import math
import platform
from pathlib import Path
import subprocess
from typing import Any

import lightning
from lightning.pytorch import LightningModule, Trainer
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import MLFlowLogger
import torch

from radio_diffusion.load_config import ExperimentConfig
from radio_diffusion.training.storage import StorageManager

_REPOSITORY_ROOT = Path(__file__).resolve().parents[3]


def _flatten_parameters(values: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Keep TOML section names and encode lists as readable JSON parameters."""
    parameters = {}
    for key, value in values.items():
        name = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            parameters.update(_flatten_parameters(value, name))
        elif isinstance(value, (list, tuple)):
            parameters[name] = json.dumps(value, default=str)
        else:
            parameters[name] = value
    return parameters


def _git_tags() -> dict[str, str]:
    """Record the source revision when this checkout has Git metadata."""
    try:
        revision = subprocess.run(
            ["git", "-C", str(_REPOSITORY_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
        status = subprocess.run(
            ["git", "-C", str(_REPOSITORY_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=5, check=True,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return {"git.commit": revision, "git.dirty": str(bool(status)).lower()}


def get_active_mlflow_experiment_id(client, experiment_name: str) -> str:
    """Find or create the experiment, with a specific error for deleted experiments."""
    from mlflow.exceptions import MlflowException

    experiment = client.get_experiment_by_name(experiment_name)
    if experiment is None:
        try:
            return client.create_experiment(experiment_name)
        except MlflowException:
            # Another launcher may have created the same experiment meanwhile.
            experiment = client.get_experiment_by_name(experiment_name)
            if experiment is None:
                raise
    return _active_experiment_id(client, experiment)


def _active_experiment_id(client, experiment) -> str:
    """Return the ID or explain how to restore a deleted experiment."""
    if experiment.lifecycle_stage == "deleted":
        raise ValueError(
            f"MLflow experiment {experiment.name!r} (ID {experiment.experiment_id}) is deleted. "
            f"Restore it on {client.tracking_uri} before launching again."
        )
    return experiment.experiment_id


def get_optuna_mlflow_experiment(client, comparison_hash: str) -> tuple[str, str]:
    """Resolve a comparison group and rename its experiment in place."""
    from mlflow.entities import ViewType

    matches = client.search_experiments(
        view_type=ViewType.ALL,
        filter_string=f"tags.comparison_hash = '{comparison_hash}' AND tags.`run.origin` = 'optuna'",
        max_results=2,
    )
    if len(matches) > 1:
        raise ValueError(f"Multiple MLflow experiments match Optuna comparison group {comparison_hash}.")
    if matches:
        experiment = matches[0]
        experiment_id = _active_experiment_id(client, experiment)
    else:
        legacy_name = StorageManager.mlflow_experiment_name("optuna", comparison_hash)
        experiment_id = get_active_mlflow_experiment_id(client, legacy_name)
        client.set_experiment_tag(experiment_id, "comparison_hash", comparison_hash)
        client.set_experiment_tag(experiment_id, "run.origin", "optuna")
        experiment = client.get_experiment(experiment_id)

    display_name = f"optuna/compare_group_{experiment_id.zfill(4)}"
    if experiment.name != display_name:
        client.rename_experiment(experiment_id, display_name)
    return experiment_id, display_name


class MLflowTrackingCallback(Callback):
    """Attach MLflow after dataset setup and log the run configuration and metrics."""

    def __init__(
        self,
        config: dict[str, Any],
        run_dir: Path,
        tracking_uri: str,
        study: str | None = None,
        experiment_name: str | None = None,
        run_id: str | None = None,
        comparison_config: ExperimentConfig | None = None,
    ) -> None:
        self.config = deepcopy(dict(config))
        self.run_dir = run_dir
        self.tracking_uri = tracking_uri
        self.study = study
        self.experiment_name = experiment_name
        self.run_id = run_id
        self.comparison_config = comparison_config
        self.logger: MLFlowLogger | None = None

    def setup(self, trainer: Trainer, pl_module: LightningModule, stage: str) -> None:
        if stage != "fit":
            return
        if self.logger is not None:
            trainer.loggers = [
                logger for logger in trainer.loggers if logger is not self.logger
            ]

        data = trainer.datamodule
        if data is None or getattr(data, "image_shape", None) is None:
            raise ValueError("MLflow tracking requires a configured, verified data module.")

        tags = {
            "dataset.variant": data.variant,
            "run_dir": str(self.run_dir),
            "python.version": platform.python_version(),
            "torch.version": str(torch.__version__),
            "lightning.version": lightning.__version__,
        }
        experiment_name = self.experiment_name
        if experiment_name is None:
            group = None
            if self.comparison_config is not None:
                group = StorageManager.comparison_hash_for_dataset(self.comparison_config, data.data_dir)
            experiment_name = StorageManager.mlflow_experiment_name("manual", group)
            tags["run.origin"] = "manual"
            if group is not None:
                tags["comparison_hash"] = group
        if self.study is not None:
            tags["study"] = self.study
        if trainer.is_global_zero:
            tags.update(_git_tags())
            if self.run_id is None:
                from mlflow.tracking import MlflowClient

                client = MlflowClient(tracking_uri=self.tracking_uri)
                get_active_mlflow_experiment_id(client, experiment_name)

        self.logger = MLFlowLogger(
            experiment_name=experiment_name,
            run_name=f"{self.config['run']['name']}_{self.run_dir.name}",
            tracking_uri=self.tracking_uri,
            tags=tags,
            log_model=False,
            synchronous=True,
            run_id=self.run_id,
        )
        trainer.loggers = [*trainer.loggers, self.logger]
        if not trainer.is_global_zero:
            return
        if self.run_id is None:
            self.logger.experiment.log_artifact(
                self.logger.run_id, str(self.run_dir / "config.toml"), artifact_path="config",
            )
        self._log_parameters(trainer, pl_module, experiment_name)

    def on_fit_end(self, trainer: Trainer, pl_module: LightningModule) -> None:
        if self.run_id is not None or self.logger is None or not trainer.is_global_zero:
            return
        checkpoint = trainer.checkpoint_callback
        if checkpoint.best_model_score is not None:
            score = float(checkpoint.best_model_score)
            if math.isfinite(score):
                metrics = {"best_val_loss": score}
                if checkpoint.best_epoch is not None:
                    metrics["best_epoch"] = checkpoint.best_epoch
                self.logger.log_metrics(metrics)

    def _log_parameters(self, trainer: Trainer, pl_module: LightningModule, experiment_name: str) -> None:
        """Log verified dataset details and the resolved experiment settings."""
        data = trainer.datamodule
        resolved = deepcopy(self.config)
        resolved["run"]["output_dir"] = str(self.run_dir.parent)
        resolved["data"].update(
            variant=data.variant,
            data_dir=str(data.data_dir),
            seed=data.seed,
            image_shape=list(data.image_shape),
            train_samples=len(data.train_dataset),
            val_samples=len(data.val_dataset),
        )
        resolved.setdefault("loss", {
            "loss": list(pl_module.loss_function.loss_names),
            "weights": list(pl_module.loss_function.weights),
        })
        parameters = _flatten_parameters(resolved)
        parameters["runtime.world_size"] = trainer.world_size
        parameters["runtime.model_parameters"] = sum(
            parameter.numel() for parameter in pl_module.model.parameters()
        )
        self.logger.log_hyperparams(parameters)
        print(
            f"MLflow experiment: {experiment_name}\n"
            f"MLflow run ID: {self.logger.run_id}\n"
            f"MLflow server: {self.tracking_uri}",
            flush=True,
        )

"""Build training components and run one validated experiment."""

from collections.abc import Sequence
from dataclasses import asdict
from importlib.util import find_spec
import math
import os
from pathlib import Path
from typing import Any, Literal
from urllib.parse import urlsplit

from radio_diffusion.paths import REPOSITORY_ROOT, load_env

load_env()

from lightning.pytorch import Trainer, seed_everything
from lightning.pytorch.callbacks import Callback, ModelCheckpoint
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.utilities.exceptions import SIGTERMException
from lightning.pytorch.utilities.rank_zero import rank_zero_only
import torch

from radio_diffusion.data.mojave import MojaveDataModule
from radio_diffusion.diffusion.ddpm import GaussianDiffusion
from radio_diffusion.diffusion.edm import EDMDiffusion
from radio_diffusion.load_config import EDMSettings, ExperimentConfig
from radio_diffusion.models.conditioned_dit import ConditionedDiT
from radio_diffusion.models.conditioned_unet import ConditionedUNet
from radio_diffusion.models.dit import DiT
from radio_diffusion.models.unet import UNet
from radio_diffusion.training.callbacks import SampleGridCallback
from radio_diffusion.training.losses import WeightedLoss
from radio_diffusion.training.module import DiffusionModule
from radio_diffusion.training.storage import RunSummary
from radio_diffusion.training.tracking import MLflowTrackingCallback


class TrainingCancelled(KeyboardInterrupt):
    """Carry the summary of a cancelled run to its launcher."""

    def __init__(self, summary: RunSummary) -> None:
        super().__init__("Training cancelled.")
        self.summary = summary


class ValidationCheckpoint(ModelCheckpoint):
    """Remember the epoch whose validation score produced the best checkpoint."""

    best_epoch: int | None = None
    was_cancelled = False

    def on_validation_end(self, trainer: Trainer, pl_module: DiffusionModule) -> None:
        previous_best = self.best_model_score
        super().on_validation_end(trainer, pl_module)
        if self.best_model_path and self.best_model_score is not previous_best:
            self.best_epoch = trainer.current_epoch + 1

    def on_exception(self, trainer: Trainer, pl_module: DiffusionModule, exception: BaseException) -> None:
        self.was_cancelled = isinstance(exception, (KeyboardInterrupt, SIGTERMException))
        super().on_exception(trainer, pl_module, exception)


def build_model(config: ExperimentConfig) -> torch.nn.Module:
    """Build the model architecture from its validated settings."""
    settings = asdict(config.model)
    model_type = config.model.type
    settings.pop("type")
    settings.pop("prediction_target")
    settings.pop("conditioning_params")
    settings.pop("conditioning_settings")
    if model_type in ("unet", "conditioned_unet"):
        for name in ("channels", "blocks_per_level", "attention_levels"):
            if isinstance(settings[name], list):
                settings[name] = tuple(settings[name])
        if model_type == "conditioned_unet":
            return ConditionedUNet(
                conditioning_params=config.conditioning_params,
                **config.conditioning_settings,
                **settings,
            )
        return UNet(**settings)
    if model_type == "dit":
        return DiT(**settings)
    if model_type == "conditioned_dit":
        return ConditionedDiT(
            conditioning_params=config.conditioning_params,
            **config.conditioning_settings,
            **settings,
        )
    raise ValueError(f"Unsupported model type: {model_type}")


def build_diffusion(config: ExperimentConfig) -> GaussianDiffusion | EDMDiffusion:
    """Build the selected diffusion process."""
    settings = asdict(config.diffusion)
    settings.pop("type")
    if isinstance(config.diffusion, EDMSettings):
        return EDMDiffusion(**settings)
    return GaussianDiffusion(
        **settings,
        prediction_target=config.model.prediction_target,
    )


def build_loss(config: ExperimentConfig) -> WeightedLoss:
    """Build the configured weighted regression and image loss."""
    return WeightedLoss(config.loss.loss, config.loss.weights)


def build_training_module(config: ExperimentConfig) -> DiffusionModule:
    """Build the Lightning module with its model, diffusion, loss, and optimizer."""
    optimizer = asdict(config.optimizer)
    optimizer_name = optimizer.pop("type")
    learning_rate = optimizer.pop("learning_rate")
    optimizer["betas"] = tuple(optimizer["betas"])
    return DiffusionModule(
        model=build_model(config),
        diffusion=build_diffusion(config),
        loss_function=build_loss(config),
        learning_rate=learning_rate,
        optimizer_name=optimizer_name,
        optimizer_kwargs=optimizer,
        validation_seed=config.run.seed,
        ssim_before_transform=config.loss.ssim_before_transform or False,
        normalization=config.data.normalization,
    )


def build_data_module(config: ExperimentConfig) -> MojaveDataModule:
    """Build the data module with the configured image shape and metadata fields."""
    settings = vars(config.data).copy()
    settings.pop("type")
    if settings["data_dir"] is not None:
        data_dir = Path(settings["data_dir"]).expanduser()
        if not data_dir.is_absolute():
            data_dir = REPOSITORY_ROOT / data_dir
        settings["data_dir"] = data_dir
    settings["expected_image_shape"] = config.sample_shape[1:]
    settings["metadata_fields"] = config.conditioning_params
    return MojaveDataModule(**settings)


def build_sample_callback(config: ExperimentConfig, run_dir: Path) -> SampleGridCallback:
    """Build sample generation with the configured frequency and conditioning."""
    return SampleGridCallback(
        output_dir=run_dir / "samples",
        settings=config.samples,
        conditioning_params=config.conditioning_params,
    )


def build_callbacks(
    config: ExperimentConfig,
    run_dir: Path,
    tracking_uri: str | None,
    *,
    save_last: bool = True,
) -> list[Callback]:
    """Build checkpoint, sample, and optional MLflow callbacks."""
    callbacks: list[Callback] = [
        ValidationCheckpoint(
            dirpath=run_dir / "checkpoints",
            filename="best",
            monitor="val_loss",
            mode="min",
            save_top_k=1,
            save_last=save_last,
            auto_insert_metric_name=False,
            save_on_train_epoch_end=False,
        )
    ]
    if config.samples.enabled:
        callbacks.append(build_sample_callback(config, run_dir))
    if tracking_uri is not None:
        callbacks.append(
            MLflowTrackingCallback(
                config=_config_values(config),
                run_dir=run_dir,
                tracking_uri=tracking_uri,
                study=config.tracking.study,
                comparison_config=config,
            )
        )
    return callbacks


def build_trainer(
    config: ExperimentConfig,
    run_dir: Path,
    *,
    extra_callbacks: Sequence[Callback] = (),
    save_last: bool = True,
    trainer_options: dict[str, Any] | None = None,
) -> Trainer:
    """Build a trainer for the run, including callbacks supplied by its launcher."""
    has_tracking_callback = any(isinstance(callback, MLflowTrackingCallback) for callback in extra_callbacks)
    tracking_uri = None if has_tracking_callback else _get_tracking_uri(config)
    callbacks = build_callbacks(config, run_dir, tracking_uri, save_last=save_last)
    options = {**asdict(config.trainer), **(trainer_options or {})}
    if "logger" not in options:
        options["logger"] = CSVLogger(save_dir=str(run_dir), name="logs")
    options.update(default_root_dir=run_dir, callbacks=[*callbacks, *extra_callbacks])
    return Trainer(**options)


def _config_values(config: ExperimentConfig) -> dict[str, Any]:
    """Convert settings into the dictionary format used by MLflow tracking."""
    values = asdict(config)
    values.pop("source_path")
    conditioning = values["samples"]["conditioning"]
    if conditioning is not None:
        metadata = conditioning.pop("values")
        values["samples"]["conditioning"] = {**conditioning, **metadata}
    return values


def _get_tracking_uri(config: ExperimentConfig) -> str | None:
    """Check optional MLflow availability and return its server address."""
    if not config.tracking.enabled:
        return None
    if find_spec("mlflow") is None:
        raise ModuleNotFoundError(
            "MLflow tracking is enabled but mlflow is not installed. "
            "Run: python -m pip install -e '.[tracking]'"
        )
    tracking_uri = os.environ.get("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
    endpoint = urlsplit(tracking_uri)
    if endpoint.scheme not in ("http", "https") or not endpoint.netloc:
        raise ValueError("MLFLOW_TRACKING_URI must be an HTTP(S) tracking server URL.")
    return tracking_uri


def seed_experiment(config: ExperimentConfig) -> None:
    """Seed model initialization and dataloader workers."""
    seed_everything(config.run.seed, workers=True)


def format_model_size_summary(model: torch.nn.Module) -> str:
    """Describe parameter counts and approximate FP32 training memory."""
    parameters = list(model.parameters())
    total = sum(parameter.numel() for parameter in parameters)
    trainable = sum(parameter.numel() for parameter in parameters if parameter.requires_grad)
    storage = sum(parameter.numel() * parameter.element_size() for parameter in parameters)
    mib = 1024**2
    # FP32 parameters, gradients, and two Adam moment buffers; no activations.
    adam_storage = trainable * 4 * 4
    return "\n".join(
        (
            f"Parameters: {total:,} total; {trainable:,} trainable",
            f"Parameter storage: {storage / mib:.1f} MiB",
            f"Approx. FP32 parameters + gradients + Adam state: "
            f"{adam_storage / mib:.1f} MiB (per model replica; excludes activations)",
        )
    )


def _format_batch_summary(config: ExperimentConfig) -> str:
    """Describe the batch size per device and across explicitly selected devices."""
    batch_size = config.data.batch_size
    devices = config.trainer.devices
    device_count = None
    if isinstance(devices, int) and devices > 0:
        device_count = devices
    elif isinstance(devices, list):
        device_count = len(devices)
    elif isinstance(devices, str) and devices not in ("auto", "-1"):
        device_count = len(devices.split(","))
    summary = f"DataLoader batch size per device: {batch_size}"
    if device_count is not None:
        summary += (
            f"\nEffective batch size across {device_count} devices: "
            f"{batch_size * device_count} (assuming distributed data parallel)"
        )
    return summary


def _prepare_training_outputs(
    config: ExperimentConfig,
    module: DiffusionModule,
    run_dir: Path,
    trainer: Trainer,
) -> None:
    """Print the chosen output paths and save the model summary."""
    if rank_zero_only.rank != 0:
        return
    summary = format_model_size_summary(module.model) + "\n" + _format_batch_summary(config)
    csv_location = ""
    if any(isinstance(logger, CSVLogger) for logger in trainer.loggers):
        csv_location = f"CSV metrics: {run_dir / 'logs'}\n"
    print(
        f"Run directory: {run_dir}\n"
        f"Checkpoints: {run_dir / 'checkpoints'}\n"
        f"{csv_location}"
        f"Model size:\n{summary}",
        flush=True,
    )
    (run_dir / "model_summary.txt").write_text(summary + "\n", encoding="utf-8")


def _summarize_training_run(
    trainer: Trainer,
    data: MojaveDataModule,
    *,
    status: Literal["completed", "cancelled"] = "completed",
) -> RunSummary:
    """Report the actual checkpoint paths, best score and prepared dataset."""
    checkpoint = trainer.checkpoint_callback
    if trainer.is_global_zero:
        print(f"Best checkpoint: {checkpoint.best_model_path}", flush=True)
        if checkpoint.last_model_path:
            print(f"Last checkpoint: {checkpoint.last_model_path}", flush=True)
    score = float(checkpoint.best_model_score) if checkpoint.best_model_score is not None else None
    return RunSummary(
        status=status,
        best_val_loss=score if score is not None and math.isfinite(score) else None,
        best_epoch=checkpoint.best_epoch,
        best_checkpoint=Path(checkpoint.best_model_path) if checkpoint.best_model_path else None,
        last_checkpoint=Path(checkpoint.last_model_path) if checkpoint.last_model_path else None,
        dataset_dir=data.data_dir,
    )


def run_training(
    config: ExperimentConfig,
    *,
    run_dir: Path,
    extra_callbacks: Sequence[Callback] = (),
    save_last: bool = True,
    trainer_options: dict[str, Any] | None = None,
) -> RunSummary:
    """Train in an existing directory and report its outcome and saved checkpoints."""
    run_dir = run_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise FileNotFoundError(f"Run directory does not exist: {run_dir}")
    seed_experiment(config)
    module = build_training_module(config)
    data = build_data_module(config)
    trainer = build_trainer(
        config, run_dir, extra_callbacks=extra_callbacks,
        save_last=save_last, trainer_options=trainer_options,
    )
    _prepare_training_outputs(config, module, run_dir, trainer)
    already_distributed = torch.distributed.is_initialized()
    try:
        trainer.fit(module, datamodule=data)
        return _summarize_training_run(trainer, data)
    except (KeyboardInterrupt, SIGTERMException, SystemExit) as error:
        # Lightning can turn a KeyboardInterrupt inside fit into SystemExit.
        if isinstance(error, SystemExit) and not trainer.checkpoint_callback.was_cancelled:
            raise
        summary = _summarize_training_run(trainer, data, status="cancelled")
        raise TrainingCancelled(summary) from error
    finally:
        # A later queued run needs a fresh group once these workers exit.
        if not already_distributed and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()

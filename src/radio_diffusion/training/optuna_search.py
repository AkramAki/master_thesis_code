"""Search model settings and retain the best checkpoints of each comparison group.

Run from the repository root in the project environment:
    python -m radio_diffusion.training.optuna_search --hours 168 --preflight

The launch prints addresses and SSH forwarding commands for MLflow and Optuna Dashboard.

Edit STUDIES to select the model and diffusion combinations to run. Each pair
gets its own Optuna study. Edit CONFIG['loss'] to start studies with a new loss.
Each trial is an MLflow run. Trial TOMLs and sample grids are saved under
OUTPUT_ROOT/optuna/<comparison_hash>/<study_id>/ and uploaded to MLflow.
The study ID comes from the prepared dataset, comparison settings, and search
definition. --output and --storage override the default output and journal paths.
One independent worker uses each GPU in SEARCH['gpus']; --gpu selects just one.
Copy best.toml for normal training after the search. KEEP_BEST_N controls how
many trial checkpoints to retain per comparison group. Study history persists.
"""

import argparse
from collections import deque
from copy import deepcopy
import fcntl
import gc
from itertools import product
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
from time import monotonic, sleep

from radio_diffusion.paths import get_path, load_env

load_env()

from lightning.pytorch import Callback, Trainer
from mlflow.tracking import MlflowClient
import optuna
from optuna.storages import JournalStorage
from optuna.storages.journal import JournalFileBackend
import tomli_w
import torch

from radio_diffusion.load_config import ExperimentConfig, load_config
from radio_diffusion.training.dashboards import ensure_mlflow_tracking_uri, optuna_dashboard_service
from radio_diffusion.training.preflight import run_config_preflight
from radio_diffusion.training.storage import RunSummary, StorageManager
from radio_diffusion.training.tracking import (
    MLflowTrackingCallback,
    get_active_mlflow_experiment_id,
    get_optuna_mlflow_experiment,
)
from radio_diffusion.training.train import (
    TrainingCancelled,
    _config_values,
    _get_tracking_uri,
    build_data_module,
    run_training,
)


# Studies to run, given as (diffusion, model).
STUDIES = [
    ("edm", "conditioned_unet"),
    ("edm", "conditioned_dit"),
    ("ddpm", "conditioned_unet"),
    ("ddpm", "conditioned_dit"),
]

# Shared settings for every study.
CONFIG = {
    "run": {"seed": 42},
    "tracking": {"enabled": True},
    "trainer": {
        "max_epochs": 200,
        "accelerator": "gpu",
        "devices": [1],  # Each worker replaces this with its selected GPU.
        "log_every_n_steps": 50,
        "check_val_every_n_epoch": 1,
    },
    "data": {
        "type": "mojave",
        "image_size": 256,
        "batch_size": 16,
        "num_workers": 10,
        "val_fraction": 0.1,
        "test_fraction": 0.1,
        "seed": 42,
        "normalization": {
            "enabled": True,
            "transform": "linear",
            "bounds": "per_image",
            "log_scale": 1.0,
            "inverse_out_of_bounds": "linear",
        },
    },
    "model": {
        "in_channels": 1,
        "out_channels": 1,
        "prediction_target": "image",
        "conditioning_params": [
            "jet_pa_deg", "jet_radial_extent_mas",
            "peak_brightness_jy_per_beam",
            "cropped_image_pixel_minimum", "cropped_image_pixel_maximum",
        ],
        "conditioning_settings": {"use_validity_masks": True},
    },
    "loss": {"loss": ["WeightedMSELoss"], "weights": [1.0]},
    "optimizer": {
        "type": "AdamW",
        "learning_rate": 0.0001,
        "weight_decay": 0.0,
        "betas": [0.9, 0.999],
        "eps": 0.00000001,
        "amsgrad": False,
    },
    "samples": {
        "enabled": True,
        "num_samples": 16,
        "every_n_epochs": 25,
        "seed": 42,
        "nrow": 4,
        "save_final_grid": True,
        "save_overlay_grid": True,
        "save_denoising_grids": True,
        "conditioning": {"mode": "auto"},
    },
}

# Fixed diffusion settings.
DIFFUSION_SETTINGS = {
    "ddpm": {"num_steps": 1000, "beta_start": 1e-4, "beta_end": 0.02, "sigma_data": 0.5},
    "edm": {
        "sigma_data": 0.5,
        "p_mean": -2.5,
        "p_std": 1.8,
        "num_steps": 25,
        "sigma_min": 0.002,
        "sigma_max": 80.0,
        "rho": 7.0,
    },
}

# Search ranges by architecture. Named choices set several model fields together.
MODEL_SEARCH_SPACES = {
    "conditioned_unet": {
        "model.blocks_per_level": [1, 2, 3, 4],
        "model.time_embedding_dim": [64, 128, 256, 512],
        "model.num_groups": [4, 8, 16],
        "width_profile": {
            "compact": {"channels": [32, 64, 96, 128]},
            "medium": {"channels": [48, 96, 144, 192]},
            "wide": {"channels": [64, 128, 192, 256]},
            "large": {"channels": [96, 192, 320, 512]},
            "extra_wide": {"channels": [128, 256, 384, 640]},
            "five_levels": {"channels": [96, 192, 256, 384, 512]},
        },
        "attention_profile": {
            "none": {"attention_levels": []},
            "low_resolution_4_heads": {"attention_levels": [3], "attention_heads": 4},
            "low_resolution_8_heads": {"attention_levels": [3], "attention_heads": 8},
            "low_resolution_16_heads": {"attention_levels": [3], "attention_heads": 16},
            "two_levels_8_heads": {"attention_levels": [2, 3], "attention_heads": 8},
        },
    },
    "conditioned_dit": {
        "model.patch_size": [8, 16, 32],
        "model.hidden_size": [512, 768, 1024],
        "model.depth": [8, 12, 16],
        "model.mlp_ratio": [2.0, 4.0],
        "model.num_heads": [4, 8, 16],
    },
}

OPTIMIZER_SEARCH_SPACE = {
    "optimizer.learning_rate": [3e-6, 1e-5, 3e-5, 1e-4, 3e-4, 1e-3],
    "optimizer.weight_decay": [0.0, 1e-4, 1e-3, 1e-2, 0.05],
}

# TPE learns from previous trials; random samples independently; grid tries all
# listed combinations. startup_trials applies only to TPE's initial random trials.
SAMPLER = {"name": "tpe", "seed": 42, "startup_trials": 10}

# Pruning stops weak trials. min_epochs counts completed epochs, starting at one.
# Supported names: successive_halving, median, none. Median uses startup_trials.
PRUNER = {
    "name": "successive_halving", "min_epochs": 35,
    "reduction_factor": 2, "startup_trials": 5,
}

SEARCH = {
    "hours": 72, "storage": "optuna.journal",
    "gpus": [1, 2, 3],
    "output_dir": "optuna", "preflight": False,
}
# Keep this many best checkpoints per comparison group across all its studies.
KEEP_BEST_N = 8
_OPTUNA_WORKER_ENV = "RADIO_DIFFUSION_OPTUNA_WORKER"


def parse_args() -> argparse.Namespace:
    """Read controls for the studies defined in this file."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--study", help="Prefix for the study labels used in tracking.")
    parser.add_argument("--experiment", help="Override the default MLflow experiment for this comparison group.")
    parser.add_argument("--storage", type=Path, help="Journal path; defaults to optuna.journal under --output.")
    parser.add_argument("--gpu", type=int, help="Run one worker on this visible GPU index.")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to OUTPUT_ROOT/optuna.")
    parser.add_argument(
        "--hours", type=float, default=SEARCH["hours"], help="Shared time budget for all studies.",
    )
    parser.add_argument("--trials", type=int, help="Optional trial limit across studies per worker.")
    parser.add_argument("--epochs", type=int, default=CONFIG["trainer"]["max_epochs"])
    parser.add_argument("--sample-every", type=int, default=CONFIG["samples"]["every_n_epochs"])
    parser.add_argument("--sampler", choices=("tpe", "random", "grid"), default=SAMPLER["name"])
    parser.add_argument(
        "--pruner", choices=("successive_halving", "median", "none"), default=PRUNER["name"],
    )
    parser.add_argument("--prune-after", type=int, default=PRUNER["min_epochs"])
    parser.add_argument(
        "--preflight", action=argparse.BooleanOptionalAction, default=SEARCH["preflight"],
        help="Check one synthetic GPU optimizer step before each trial; excludes sampling.",
    )
    args = parser.parse_args()
    if not math.isfinite(args.hours) or args.hours <= 0:
        parser.error("--hours must be finite and positive.")
    if args.epochs < 1 or args.sample_every < 1:
        parser.error("--epochs and --sample-every must be positive.")
    if args.pruner != "none" and not 1 <= args.prune_after < args.epochs:
        parser.error("Require 1 <= --prune-after < --epochs, or use --pruner none.")
    if args.trials is not None and args.trials < 1:
        parser.error("--trials must be positive.")
    args.output = (args.output or get_path("OUTPUT_ROOT") / SEARCH["output_dir"]).expanduser().resolve()
    args.storage = (args.storage or args.output / SEARCH["storage"]).expanduser().resolve()
    return args


def study_arguments(args: argparse.Namespace) -> list[argparse.Namespace]:
    """Build the worker settings for each enabled model and diffusion pair."""
    if not STUDIES or len(set(STUDIES)) != len(STUDIES):
        raise ValueError("STUDIES must contain at least one pair with no duplicates.")
    settings = []
    for diffusion_type, model_type in STUDIES:
        if diffusion_type not in DIFFUSION_SETTINGS or model_type not in MODEL_SEARCH_SPACES:
            raise ValueError(f"Unknown diffusion or model in STUDIES: {(diffusion_type, model_type)!r}.")
        label = f"{diffusion_type}-{model_type.replace('_', '-')}"
        if args.study:
            label = f"{args.study}-{label}"
        settings.append(argparse.Namespace(**{
            **vars(args), "diffusion_type": diffusion_type, "model_type": model_type, "study": label,
        }))
    return settings


def collect_search_parameter_choices(model_type: str) -> dict[str, list]:
    """Return the allowed values for each parameter Optuna can choose."""
    options = {**MODEL_SEARCH_SPACES[model_type], **OPTIMIZER_SEARCH_SPACE}
    fixed = {"model.type", "diffusion.type", "trainer.max_epochs", "samples.every_n_epochs", "tracking.study"}
    if fixed.intersection(options):
        raise ValueError("Set the model, diffusion, epochs, sample frequency and study outside the search space.")
    choices = {
        name: list(values) if isinstance(values, dict) else values
        for name, values in options.items()
    }
    if not choices or any(not isinstance(items, list) or not items for items in choices.values()):
        raise ValueError("Define at least one search parameter with a nonempty candidate list.")
    return choices


def base_config(args: argparse.Namespace) -> dict:
    """Combine the shared settings with one fixed model and diffusion method."""
    values = deepcopy(CONFIG)
    values["run"]["name"] = f"{args.diffusion_type}_{args.model_type}"
    values["model"]["type"] = args.model_type
    values["diffusion"] = {**DIFFUSION_SETTINGS[args.diffusion_type], "type": args.diffusion_type}
    values["trainer"]["max_epochs"] = args.epochs
    values["samples"]["every_n_epochs"] = args.sample_every
    return values


def build_config_from_trial_suggestions(trial, args: argparse.Namespace) -> ExperimentConfig:
    """Ask Optuna for trial values and apply them to a copy of the base config."""
    values = base_config(args)
    model_options = MODEL_SEARCH_SPACES[args.model_type]
    for path, choices in collect_search_parameter_choices(args.model_type).items():
        selected = trial.suggest_categorical(path, choices)
        profiles = model_options.get(path)
        if isinstance(profiles, dict):
            values["model"].update(deepcopy(profiles[selected]))
            continue
        *parents, key = path.split(".")
        section = values
        for parent in parents:
            section = section.setdefault(parent, {})
        section[key] = selected
    values["run"]["name"] += f"_trial_{trial.number:05d}"
    if getattr(args, "gpu", None) is not None:
        values["trainer"]["devices"] = [args.gpu]
    values["tracking"]["study"] = args.study
    return ExperimentConfig.from_dict(values, Path(__file__).resolve())


def validate_search(args: argparse.Namespace) -> ExperimentConfig:
    """Check that all candidate configs are valid and can share one study."""
    choices = collect_search_parameter_choices(args.model_type)
    study_comparison_settings = None
    for candidate in product(*choices.values()):
        parameters = dict(zip(choices, candidate))
        try:
            config = build_config_from_trial_suggestions(optuna.trial.FixedTrial(parameters), args)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Invalid search combination {parameters}: {exc}") from exc
        devices = config.trainer.devices
        if devices != 1 and not (isinstance(devices, list) and len(devices) == 1):
            raise ValueError("Search trials support one device; use devices=1 or devices=[index].")
        if not config.tracking.enabled:
            raise ValueError("Enable CONFIG['tracking']['enabled'] for the search.")
        # Compare config settings before preparing the dataset and getting its real hash.
        candidate_comparison_settings = (
            config.data.data_dir,
            config.data.image_size,
            StorageManager.comparison_hash(config, data_hash="unprepared-dataset"),
        )
        if study_comparison_settings is None:
            study_comparison_settings = candidate_comparison_settings
        elif candidate_comparison_settings != study_comparison_settings:
            raise ValueError(
                "Keep data, validation noise, loss and prediction target fixed within a study."
            )
    _get_tracking_uri(config)
    if args.preflight and not torch.cuda.is_available():
        raise RuntimeError("--preflight requires a visible CUDA GPU.")
    return config


def make_sampler(args: argparse.Namespace):
    """Choose the algorithm that proposes trial parameters."""
    seed = SAMPLER["seed"] + (getattr(args, "gpu", None) or 0)
    if args.sampler == "tpe":
        return optuna.samplers.TPESampler(
            seed=seed, n_startup_trials=SAMPLER["startup_trials"], constant_liar=True,
        )
    if args.sampler == "random":
        return optuna.samplers.RandomSampler(seed=seed)
    choices = collect_search_parameter_choices(args.model_type)
    return optuna.samplers.GridSampler(choices, seed=SAMPLER["seed"])


def make_pruner(args: argparse.Namespace):
    """Choose whether and when unpromising trials stop early."""
    if args.pruner == "none":
        return optuna.pruners.NopPruner()
    if args.pruner == "median":
        return optuna.pruners.MedianPruner(
            n_startup_trials=PRUNER["startup_trials"], n_warmup_steps=args.prune_after,
        )
    return optuna.pruners.SuccessiveHalvingPruner(
        min_resource=args.prune_after, reduction_factor=PRUNER["reduction_factor"],
    )


def get_search_settings(args: argparse.Namespace) -> dict:
    """Return the settings recorded in the journal and used to identify a study."""
    config = base_config(args)
    config["trainer"].pop("devices", None)
    return {
        "config": config,
        "search_space": {**MODEL_SEARCH_SPACES[args.model_type], **OPTIMIZER_SEARCH_SPACE},
        "sampler": {**SAMPLER, "name": args.sampler},
        "pruner": {**PRUNER, "name": args.pruner, "min_epochs": args.prune_after},
        "preflight": args.preflight,
    }


def create_study(args: argparse.Namespace, comparison_hash: str) -> optuna.Study:
    """Open the journal study identified by its comparison group and search settings."""
    settings = get_search_settings(args)
    study_id = StorageManager.study_id(comparison_hash, settings)
    args.storage.parent.mkdir(parents=True, exist_ok=True)
    study = optuna.create_study(
        study_name=study_id, storage=JournalStorage(JournalFileBackend(str(args.storage))),
        direction="minimize", sampler=make_sampler(args), pruner=make_pruner(args),
        load_if_exists=True,
    )
    previous = study.user_attrs.get("search_settings")
    if previous is not None and previous != settings:
        raise ValueError(f"The saved search settings do not match study {study_id}.")
    if previous is None:
        study.set_user_attr("search_settings", settings)
        study.set_user_attr("comparison_hash", comparison_hash)
        study.set_user_attr("label", args.study)
    return study


def without_none(values: dict) -> dict:
    """Omit optional unset values, which TOML cannot represent."""
    return {
        key: without_none(value) if isinstance(value, dict) else value
        for key, value in values.items() if value is not None
    }


def save_trial_config(
    trial: optuna.Trial, config: ExperimentConfig, storage: StorageManager,
) -> tuple[ExperimentConfig, Path]:
    """Save the generated TOML through storage and record its path in Optuna."""
    config_toml = tomli_w.dumps(without_none(_config_values(config)))
    run_dir = storage.create_optuna_trial(
        trial.study.user_attrs["comparison_hash"], trial.study.study_name, trial.number, config_toml,
    )
    path = run_dir / "config.toml"
    config = load_config(path)
    trial.set_user_attr("run_dir", str(run_dir))
    trial.set_user_attr("config_path", str(path))
    return config, run_dir


def start_mlflow_run(trial, args: argparse.Namespace):
    """Give every tested model a run, including models rejected by preflight."""
    client = MlflowClient(tracking_uri=args.tracking_uri)
    study_number = trial.study._study_id + 1
    run = client.create_run(
        args.experiment_id, run_name=f"optuna_study_{study_number:04d}/trial_{trial.number:05d}",
        tags={
            "optuna.study": args.study, "optuna.trial": str(trial.number),
            "optuna.study_id": trial.study.study_name, "run.origin": "optuna",
            "comparison_hash": trial.study.user_attrs["comparison_hash"],
            "optuna.state": "RUNNING", "optuna.sampler": args.sampler,
            "optuna.pruner": args.pruner,
            "optuna.gpu": str(getattr(args, "gpu", None)),
        },
    )
    trial.set_user_attr("mlflow_run_id", run.info.run_id)
    trial.set_user_attr("mlflow_experiment_id", args.experiment_id)
    return client, run.info.run_id


def cleanup_memory() -> None:
    """Release memory from discarded trial models."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def check_preflight(trial, config: ExperimentConfig, run_dir: Path, client, run_id: str):
    """Reuse the synthetic training check with a separate, disposable model."""
    try:
        report = run_config_preflight(config)
    finally:
        cleanup_memory()
    trial.set_user_attr("preflight", report)
    path = run_dir / "preflight.json"
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    client.log_artifact(run_id, str(path), artifact_path="preflight")
    if not report["success"]:
        raise torch.cuda.OutOfMemoryError(report["error"] or "GPU preflight failed.")


class TrialFeedback(Callback):
    """Keep the best score in memory and report validation progress to Optuna."""

    def __init__(self, trial) -> None:
        self.trial = trial
        self.best_score = math.inf
        self.pruned = False

    def on_fit_start(self, trainer: Trainer, pl_module) -> None:
        self.trial.set_user_attr("model_parameters", sum(p.numel() for p in pl_module.model.parameters()))

    def on_validation_end(self, trainer: Trainer, pl_module) -> None:
        if trainer.sanity_checking:
            return
        score = trainer.callback_metrics.get("val_loss")
        if score is None:
            raise RuntimeError("Validation did not log val_loss.")
        value = float(score)
        if not math.isfinite(value):
            raise FloatingPointError("Validation loss is not finite.")
        self.best_score = min(self.best_score, value)
        self.trial.set_user_attr("best_val_loss", self.best_score)
        self.trial.report(value, step=trainer.current_epoch + 1)
        if self.trial.should_prune():
            # Stop after Lightning's checkpoint callback can save this epoch.
            self.pruned = True
            trainer.should_stop = True


def fit_trial(trial, config, args, run_dir: Path, run_id: str) -> RunSummary:
    """Train a trial with Optuna's pruning callback and best checkpoint only."""
    feedback = TrialFeedback(trial)
    tracking = MLflowTrackingCallback(
        config=_config_values(config), run_dir=run_dir,
        tracking_uri=args.tracking_uri, study=args.study,
        experiment_name=args.experiment, run_id=run_id,
    )
    try:
        summary = run_training(
            config, run_dir=run_dir, extra_callbacks=[tracking, feedback], save_last=False,
            trainer_options={"logger": False, "num_sanity_val_steps": 0, "enable_progress_bar": False},
        )
    except TrainingCancelled as error:
        return error.summary
    if feedback.pruned:
        summary.status = "pruned"
    return summary


def finish_mlflow_run(client, run_id: str, trial, state: str) -> None:
    """Record the final Optuna outcome on its MLflow run."""
    try:
        client.set_tag(run_id, "optuna.state", state)
        best = trial.user_attrs.get("best_val_loss")
        if best is not None:
            client.log_metric(run_id, "best_val_loss", best)
        status = {"FAIL": "FAILED", "CANCELLED": "KILLED"}.get(state, "FINISHED")
        client.set_terminated(run_id, status=status)
    except Exception as exc:
        print(f"Trial {trial.number}: could not finalize MLflow run {run_id}: {exc}", flush=True)


def objective(trial, args: argparse.Namespace, storage: StorageManager) -> float:
    """Train one trial, record its outcome, and apply checkpoint retention."""
    config = build_config_from_trial_suggestions(trial, args)
    config, run_dir = save_trial_config(trial, config, storage)
    comparison_hash = trial.study.user_attrs["comparison_hash"]
    client, run_id = start_mlflow_run(trial, args)
    state, started = "FAIL", monotonic()
    summary_saved = False
    try:
        client.log_artifact(run_id, str(config.source_path), artifact_path="config")
        for name, value in trial.params.items():
            client.log_param(run_id, name, value)
        if args.preflight:
            check_preflight(trial, config, run_dir, client, run_id)
        summary = fit_trial(trial, config, args, run_dir, run_id)
        score = summary.best_val_loss
        if summary.status == "completed" and (score is None or summary.best_checkpoint is None):
            raise FloatingPointError("Training produced no scored checkpoint.")
        trial.set_user_attr("best_val_loss", score)
        storage.write_run_summary(run_dir, summary, config=config, comparison_hash=comparison_hash)
        summary_saved = True
        storage.retain_best_optuna_checkpoints(comparison_hash, KEEP_BEST_N)
        if summary.status == "pruned":
            raise optuna.TrialPruned("Stopped by the validation pruner.")
        if summary.status == "cancelled":
            raise KeyboardInterrupt
        state = "COMPLETE"
        return score
    except optuna.TrialPruned:
        state = "PRUNED"
        raise
    except KeyboardInterrupt:
        state = "CANCELLED"
        if not summary_saved:
            storage.write_run_summary(run_dir, RunSummary(status="cancelled"), comparison_hash=comparison_hash)
        raise
    except Exception as exc:
        trial.set_user_attr("error", str(exc))
        if not summary_saved:
            storage.discard_optuna_trial_checkpoints(run_dir)
            storage.write_run_summary(run_dir, RunSummary(status="failed"), comparison_hash=comparison_hash)
        raise
    finally:
        trial.set_user_attr("elapsed_seconds", monotonic() - started)
        finish_mlflow_run(client, run_id, trial, state)


def after_trial(study, trial) -> None:
    """Keep a copy of the winning config and free each discarded model."""
    if trial.state == optuna.trial.TrialState.COMPLETE:
        folder = Path(trial.user_attrs["config_path"]).parent.parent
        # Other GPUs may finish concurrently. Choose the winner while locked.
        with (folder / ".best.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            winner = study.best_trial
            temporary = folder / "best.toml.tmp"
            shutil.copyfile(winner.user_attrs["config_path"], temporary)
            temporary.replace(folder / "best.toml")
        if winner.number == trial.number:
            print(f"Best config: {folder / 'best.toml'}", flush=True)
    cleanup_memory()


def optimize_worker(
    studies: list[tuple[optuna.Study, argparse.Namespace]], args: argparse.Namespace, storage: StorageManager,
) -> None:
    """Rotate through studies on one device within a shared time and trial budget."""
    pending = deque(studies)
    if args.gpu is not None:
        pending.rotate(-args.gpu)
    deadline = monotonic() + args.hours * 3600
    attempts = 0
    while pending and (args.trials is None or attempts < args.trials):
        remaining = deadline - monotonic()
        if remaining <= 0:
            break
        study, settings = pending.popleft()
        if isinstance(study.sampler, optuna.samplers.GridSampler) and study.sampler.is_exhausted(study):
            continue
        print(f"Worker GPU: {args.gpu}; study: {settings.study}", flush=True)
        study.optimize(
            lambda trial: objective(trial, settings, storage), n_trials=1,
            timeout=remaining, n_jobs=1, gc_after_trial=True,
            catch=(torch.cuda.OutOfMemoryError, FloatingPointError), callbacks=[after_trial],
        )
        attempts += 1
        pending.append((study, settings))


def launch_workers(args: argparse.Namespace) -> None:
    """Start one process per selected GPU and stop the others on a fatal error."""
    gpus = SEARCH["gpus"]
    if not gpus or len(set(gpus)) != len(gpus):
        raise ValueError("SEARCH['gpus'] must contain distinct GPU indices.")
    if any(gpu < 0 or gpu >= torch.cuda.device_count() for gpu in gpus):
        raise ValueError(f"GPU indices {gpus} are not all visible to PyTorch.")
    worker_environment = {
        **os.environ, _OPTUNA_WORKER_ENV: "1", "MLFLOW_TRACKING_URI": args.tracking_uri,
    }
    processes = {}
    try:
        for gpu in gpus:
            command = [
                sys.executable, "-m", "radio_diffusion.training.optuna_search",
                *sys.argv[1:], "--gpu", str(gpu),
            ]
            processes[subprocess.Popen(command, env=worker_environment)] = gpu
        while processes:
            for process, gpu in list(processes.items()):
                code = process.poll()
                if code is None:
                    continue
                del processes[process]
                if code:
                    raise RuntimeError(f"Worker on GPU {gpu} exited with status {code}.")
            if processes:
                sleep(1)
    finally:
        for process in processes:
            if process.poll() is None:
                process.terminate()
        for process in processes:
            process.wait()


def print_result(study) -> int:
    """Report the best completed trial across all workers."""
    if not study.get_trials(states=(optuna.trial.TrialState.COMPLETE,)):
        print("No completed trials. Review failed/pruned trials in Optuna and MLflow.")
        return 1
    best = study.best_trial
    print(f"Best trial: {best.number}\nValidation loss: {best.value}")
    print(json.dumps(best.params, indent=2))
    print(f"Config: {best.user_attrs['config_path']}")
    return 0


def prepare_studies(
    args: argparse.Namespace, storage: StorageManager,
) -> list[tuple[optuna.Study, argparse.Namespace]]:
    """Validate the enabled searches and open their studies against one prepared dataset."""
    configs = [(settings, validate_search(settings)) for settings in study_arguments(args)]
    data = build_data_module(configs[0][1])
    data.prepare_data()
    client = MlflowClient(tracking_uri=args.tracking_uri)
    if args.experiment:
        experiment_id = get_active_mlflow_experiment_id(client, args.experiment)
    experiments = {}
    studies = []
    for settings, config in configs:
        comparison_hash = storage.comparison_hash_for_dataset(config, data.data_dir)
        if comparison_hash is None:
            raise ValueError(f"Expected a completed dataset summary with sample checksums in {data.data_dir}.")
        if args.experiment:
            settings.experiment_id, settings.experiment = experiment_id, args.experiment
        else:
            if comparison_hash not in experiments:
                args.output.mkdir(parents=True, exist_ok=True)
                with (args.output / ".mlflow-experiments.lock").open("a") as lock:
                    fcntl.flock(lock, fcntl.LOCK_EX)
                    experiments[comparison_hash] = get_optuna_mlflow_experiment(client, comparison_hash)
            settings.experiment_id, settings.experiment = experiments[comparison_hash]
        study = create_study(settings, comparison_hash)
        study_dir = storage.get_optuna_study_directory(comparison_hash, study.study_name)
        print(
            f"Study: {settings.study} ({study.study_name})\nComparison group: {comparison_hash}\n"
            f"MLflow experiment: {settings.experiment}\nStorage: {settings.storage}\n"
            f"Output directory: {study_dir}", flush=True,
        )
        studies.append((study, settings))
    return studies


def main() -> int:
    """Launch the GPU pool, or run a single worker selected with --gpu."""
    args = parse_args()
    if KEEP_BEST_N < 0:
        raise ValueError("KEEP_BEST_N must be nonnegative.")
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
    storage = StorageManager(args.output.parent, optuna_root=args.output)
    args.tracking_uri = ensure_mlflow_tracking_uri()
    studies = prepare_studies(args, storage)
    if _OPTUNA_WORKER_ENV not in os.environ:
        optuna_dashboard_service(args.storage).start()
    print("The budget stops new trials; active trials can finish afterward.", flush=True)
    if args.gpu is None and CONFIG["trainer"]["accelerator"] != "cpu":
        launch_workers(args)
    else:
        optimize_worker(studies, args, storage)
        if args.gpu is not None:
            return 0
    results = []
    for study, settings in studies:
        print(f"\n{settings.study}")
        results.append(print_result(study))
    return int(any(results))


if __name__ == "__main__":
    raise SystemExit(main())

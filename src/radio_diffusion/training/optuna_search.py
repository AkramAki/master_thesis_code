"""Search model settings and retain the best checkpoints of each comparison group.

Run from the repository root in the project environment:
    python -m radio_diffusion.training.optuna_search --study dit-search --hours 72
    python -m radio_diffusion.training.optuna_search --study dit-search --preflight

The launch prints addresses and SSH forwarding commands for MLflow and Optuna Dashboard.

Edit CONFIG, SEARCH_SPACE, CONDITIONING_CHOICES, SAMPLER, and PRUNER below.
Each trial is an MLflow run. Trial TOMLs and sample grids are saved under
OUTPUT_ROOT/optuna/<comparison_hash>/<study_id>/ and uploaded to MLflow.
The study ID comes from the prepared dataset, comparison settings, and search
definition. --output and --storage override the default output and journal paths.
One independent worker uses each GPU in SEARCH['gpus']; --gpu selects just one.
Copy best.toml for normal training after the search. KEEP_BEST_N controls how
many trial checkpoints to retain per comparison group. Study history persists.
"""

import argparse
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


# Fixed settings, with the same sections as an experiment TOML. A setting in
# SEARCH_SPACE replaces its CONFIG value. Removing it from SEARCH_SPACE fixes it.
CONFIG = {
    "run": {"name": "optuna", "seed": 42},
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
        "type": "conditioned_dit",
        "in_channels": 1,
        "out_channels": 1,
        "patch_size": 16,
        "hidden_size": 780,
        "depth": 20,
        "num_heads": 10,
        "mlp_ratio": 4.0,
        "conditioning_params": [
            "jet_pa_deg", "jet_radial_extent_mas",
            "peak_brightness_jy_per_beam",
            "cropped_image_pixel_minimum", "cropped_image_pixel_maximum",
        ],
        "conditioning_settings": {"use_validity_masks": True},
    },
    "diffusion": {"num_steps": 1000, "beta_start": 0.0001, "beta_end": 0.02},
    "loss": {"loss": ["MSELoss"], "weights": [1.0]},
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
        "num_samples": 4,
        "every_n_epochs": 25,
        "seed": 42,
        "nrow": 2,
        "save_final_grid": True,
        "save_denoising_grids": False,
        "conditioning": {"mode": "auto"},
    },
}

# Each key is a dotted CONFIG path; each list contains candidate values.
# Add another scalar setting, e.g. "optimizer.learning_rate": [0.0001, 0.0003].
# Keep the dataset and evaluation settings fixed in CONFIG for each study.
# Widths must divide by heads; patch sizes must divide both image dimensions.
# These example ranges have not been checked against the server's GPU memory.
SEARCH_SPACE = {
    "model.patch_size": [8, 16, 32],
    "model.hidden_size": [512, 768, 1024],
    "model.depth": [8, 12, 16],
    "model.mlp_ratio": [2.0, 4.0],
    "model.num_heads": [4, 8, 16],
}

# Named combinations are one additional categorical parameter. Use {} to keep
# CONFIG's conditioning fixed. Per-image normalization requires both scale fields.
CONDITIONING_CHOICES = {
    "pixel_scale": [
        "cropped_image_pixel_minimum", "cropped_image_pixel_maximum",
    ],
    "jet": [
        "jet_pa_deg", "jet_radial_extent_mas",
        "cropped_image_pixel_minimum", "cropped_image_pixel_maximum",
    ],
    "jet_and_peak": [
        "jet_pa_deg", "jet_radial_extent_mas",
        "peak_brightness_jy_per_beam",
        "cropped_image_pixel_minimum", "cropped_image_pixel_maximum",
    ],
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
    "study": "dit-search", "hours": 72, "storage": "optuna.journal",
    "gpus": [1, 2, 3],
    "output_dir": "optuna", "preflight": False,
}
# Keep this many best checkpoints per comparison group across all its studies.
KEEP_BEST_N = 8
_OPTUNA_WORKER_ENV = "RADIO_DIFFUSION_OPTUNA_WORKER"


def parse_args() -> argparse.Namespace:
    """Read search controls; experiment settings stay in CONFIG."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--study", default=SEARCH["study"], help="Search label used for tracking.")
    parser.add_argument("--experiment", help="Override the default MLflow experiment for this comparison group.")
    parser.add_argument("--storage", type=Path, help="Journal path; defaults to optuna.journal under --output.")
    parser.add_argument("--gpu", type=int, help="Run one worker on this visible GPU index.")
    parser.add_argument("--output", type=Path, help="Output directory; defaults to OUTPUT_ROOT/optuna.")
    parser.add_argument(
        "--hours", type=float, default=SEARCH["hours"], help="Search budget per launch (default: 72).",
    )
    parser.add_argument("--trials", type=int, help="Optional trial limit per worker per launch.")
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


def collect_search_parameter_choices() -> dict[str, list]:
    """Return the allowed values for each parameter Optuna can choose."""
    choices = deepcopy(SEARCH_SPACE)
    if "model.type" in choices:
        raise ValueError("Keep model.type fixed in CONFIG.")
    managed = {"trainer.max_epochs", "samples.every_n_epochs", "tracking.study"}
    if managed.intersection(choices):
        raise ValueError("Set epochs, sample frequency, and study through CONFIG/CLI, not SEARCH_SPACE.")
    if CONDITIONING_CHOICES:
        if CONFIG["model"]["type"] != "conditioned_dit":
            raise ValueError("Set CONDITIONING_CHOICES = {} for an unconditioned model.")
        if "model.conditioning_params" in choices:
            raise ValueError("Define conditioning combinations in CONDITIONING_CHOICES.")
        choices["conditioning"] = list(CONDITIONING_CHOICES)
    if not choices or any(not isinstance(items, list) or not items for items in choices.values()):
        raise ValueError("Define at least one search parameter with a nonempty candidate list.")
    return choices


def build_config_from_trial_suggestions(trial, args: argparse.Namespace) -> ExperimentConfig:
    """Ask Optuna for trial values and apply them to a copy of the base config."""
    values = deepcopy(CONFIG)
    for path, choices in collect_search_parameter_choices().items():
        selected = trial.suggest_categorical(path, choices)
        if path == "conditioning":
            values["model"]["conditioning_params"] = list(CONDITIONING_CHOICES[selected])
            continue
        *parents, key = path.split(".")
        section = values
        for parent in parents:
            section = section.setdefault(parent, {})
        section[key] = selected
    values["run"]["name"] += f"_trial_{trial.number:05d}"
    values["trainer"]["max_epochs"] = args.epochs
    if getattr(args, "gpu", None) is not None:
        values["trainer"]["devices"] = [args.gpu]
    values["tracking"]["study"] = args.study
    values["samples"]["every_n_epochs"] = args.sample_every
    return ExperimentConfig.from_dict(values, Path(__file__).resolve())


def validate_search(args: argparse.Namespace) -> ExperimentConfig:
    """Check that all candidate configs are valid and can share one study."""
    choices = collect_search_parameter_choices()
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
                "Keep the dataset, split, normalization, loss and prediction target fixed within a study."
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
    return optuna.samplers.GridSampler(collect_search_parameter_choices(), seed=SAMPLER["seed"])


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
    config = deepcopy(CONFIG)
    config["trainer"].pop("devices", None)
    config["trainer"]["max_epochs"] = args.epochs
    config["samples"]["every_n_epochs"] = args.sample_every
    return {
        "config": config, "search_space": SEARCH_SPACE,
        "conditioning": CONDITIONING_CHOICES,
        "sampler": {**SAMPLER, "name": args.sampler},
        "pruner": {**PRUNER, "name": args.pruner, "min_epochs": args.prune_after},
        "preflight": args.preflight,
    }


def get_dataset_comparison_hash(config: ExperimentConfig, storage: StorageManager) -> str:
    """Prepare or reuse the training dataset and return its comparison hash."""
    data = build_data_module(config)
    data.prepare_data()
    comparison_hash = storage.comparison_hash_for_dataset(config, data.data_dir)
    if comparison_hash is None:
        raise ValueError(f"Expected a completed dataset summary with sample checksums in {data.data_dir}.")
    return comparison_hash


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


def optimize_worker(study, args: argparse.Namespace, storage: StorageManager) -> None:
    """Run sequential trials on one GPU, sharing study history with the others."""
    print(f"Worker GPU: {args.gpu}; study: {study.study_name}", flush=True)
    study.optimize(
        lambda trial: objective(trial, args, storage), n_trials=args.trials,
        timeout=args.hours * 3600, n_jobs=1, gc_after_trial=True,
        catch=(torch.cuda.OutOfMemoryError, FloatingPointError), callbacks=[after_trial],
    )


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


def main() -> int:
    """Launch the GPU pool, or run a single worker selected with --gpu."""
    args = parse_args()
    if KEEP_BEST_N < 0:
        raise ValueError("KEEP_BEST_N must be nonnegative.")
    if args.gpu is not None:
        torch.cuda.set_device(args.gpu)
    config = validate_search(args)
    storage = StorageManager(args.output.parent, optuna_root=args.output)
    comparison_hash = get_dataset_comparison_hash(config, storage)
    args.tracking_uri = ensure_mlflow_tracking_uri()
    client = MlflowClient(tracking_uri=args.tracking_uri)
    if args.experiment:
        args.experiment_id = get_active_mlflow_experiment_id(client, args.experiment)
    else:
        args.output.mkdir(parents=True, exist_ok=True)
        # Keep lookup, creation, and rename together for launchers sharing this output root.
        with (args.output / ".mlflow-experiments.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            args.experiment_id, args.experiment = get_optuna_mlflow_experiment(client, comparison_hash)
    study = create_study(args, comparison_hash)
    if _OPTUNA_WORKER_ENV not in os.environ:
        optuna_dashboard_service(args.storage).start()
    study_dir = storage.get_optuna_study_directory(comparison_hash, study.study_name)
    print(
        f"Study: {args.study} ({study.study_name})\nComparison group: {comparison_hash}\n"
        f"MLflow experiment: {args.experiment}\nStorage: {args.storage}\n"
        f"Output directory: {study_dir}", flush=True,
    )
    print("The budget stops new trials; active trials can finish afterward.", flush=True)
    if args.gpu is None and config.trainer.accelerator != "cpu":
        launch_workers(args)
    else:
        optimize_worker(study, args, storage)
        if args.gpu is not None:
            return 0
    return print_result(study)


if __name__ == "__main__":
    raise SystemExit(main())

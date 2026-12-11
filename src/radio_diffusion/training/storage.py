"""Manage local outputs for manual training and Optuna trials."""

from dataclasses import asdict, dataclass
from datetime import datetime
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from shutil import copy2
from typing import TYPE_CHECKING, Any, Literal
from uuid import uuid4

from radio_diffusion.load_config import EDMSettings, ExperimentConfig, NormalizationSettings, load_config

# Only needed when calling LoadModel so import it only there
# Keep this for type checking
if TYPE_CHECKING:
    from torch import nn

    from radio_diffusion.diffusion.ddpm import GaussianDiffusion
    from radio_diffusion.normalization import ImageIntensityTransform


@dataclass
class RunSummary:
    """The status, validation score, and checkpoint paths for one run."""

    status: Literal["completed", "pruned", "cancelled", "failed"]
    best_val_loss: float | None = None
    best_epoch: int | None = None
    best_checkpoint: Path | None = None
    last_checkpoint: Path | None = None
    dataset_dir: Path | None = None


@dataclass
class ModelBundle:
    """The components and metadata needed to use a trained model.

    The model predicts noise or a clean image for a single timestep, depending
    on the configuration. The diffusion object holds the noise schedule and
    generates an image by calling the model at each step of the sampling loop.
    """

    model: "nn.Module"
    diffusion: "GaussianDiffusion"
    config: ExperimentConfig
    normalizer: "ImageIntensityTransform"
    dataset_metadata: dict[str, Any]
    checkpoint_metadata: dict[str, Any]


def _get_image_size_from_config(config: ExperimentConfig) -> int:
    """Return data.image_size, which gives the height and width of a square image."""
    size = config.data.image_size
    if size is None:
        raise ValueError("Set data.image_size to organize training outputs.")
    return size


def _create_hash_from_settings(settings: dict[str, Any]) -> str:
    """Hash settings as JSON with sorted keys and return the SHA-256 digest."""
    encoded = json.dumps(settings, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return sha256(encoded.encode("utf-8")).hexdigest()


def _validate_directory_name(name: str) -> str:
    """Return the name if it can be used as a single directory component."""
    if not name or Path(name).name != name or name in (".", ".."):
        raise ValueError(f"Expected a single directory name, got {name!r}.")
    return name


def _save_json_atomically(final_summary_path: Path, summary: dict[str, Any]) -> None:
    """Publish the summary in one go so parallel Optuna workers read complete JSON."""
    temporary_summary_path = final_summary_path.with_suffix(".json.tmp")
    summary_json = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    temporary_summary_path.write_text(summary_json, encoding="utf-8")
    temporary_summary_path.replace(final_summary_path)


class StorageManager:
    """Create run directories, record results, and load saved models."""

    def __init__(self, output_root: Path, *, optuna_root: Path | None = None) -> None:
        self.output_root = output_root
        self.optuna_root = output_root / "optuna" if optuna_root is None else optuna_root

    @staticmethod
    def data_hash(preprocessing_hash: str, sample_checksums: dict[str, str]) -> str:
        """Identify the prepared dataset from its recipe and saved sample names and bytes."""
        return _create_hash_from_settings({
            "preprocessing_hash": preprocessing_hash,
            "sample_checksums": sample_checksums,
        })

    @staticmethod
    def comparison_hash(config: ExperimentConfig, *, data_hash: str) -> str:
        """Group scores by dataset, split, normalization, loss, target, and validation noise."""
        data = config.data
        normalization = asdict(data.normalization)
        normalization["log_scale"] = float(data.normalization.log_scale)
        diffusion = config.diffusion
        validation_noise: dict[str, Any] = {"type": diffusion.type}
        if isinstance(diffusion, EDMSettings):
            validation_noise.update(p_mean=float(diffusion.p_mean), p_std=float(diffusion.p_std))
        else:
            validation_noise.update(
                num_steps=diffusion.num_steps,
                beta_start=float(diffusion.beta_start),
                beta_end=float(diffusion.beta_end),
            )
        if "WeightedMSELoss" in config.loss.loss:
            validation_noise["sigma_data"] = float(diffusion.sigma_data)
        return _create_hash_from_settings({
            "data_hash": data_hash,
            "split": [data.seed, float(data.val_fraction), float(data.test_fraction)],
            "normalization": normalization,
            "loss": list(zip(config.loss.loss, map(float, config.loss.weights))),
            "ssim_before_transform": bool(config.loss.ssim_before_transform),
            "prediction_target": config.model.prediction_target,
            "validation_noise": validation_noise,
        })[:16]

    @classmethod
    def hashes_for_dataset(cls, config: ExperimentConfig, dataset_dir: Path) -> dict[str, str]:
        """Return all three hashes from the completed dataset summary and run config."""
        summary_path = dataset_dir / "dataset_summary.json"
        if not summary_path.is_file():
            return {}
        dataset_summary = json.loads(summary_path.read_text(encoding="utf-8"))
        preprocessing_hash = dataset_summary.get("preprocessing_hash")
        if dataset_summary.get("preprocessing_finished") is not True or not preprocessing_hash:
            return {}
        sample_files = dataset_summary.get("sample_files")
        sample_checksums = dataset_summary.get("sample_checksums")
        if not isinstance(sample_files, list) or not isinstance(sample_checksums, dict):
            return {}
        if not sample_checksums or sample_checksums.keys() != set(sample_files):
            return {}
        data_hash = cls.data_hash(preprocessing_hash, sample_checksums)
        return {
            "preprocessing_hash": preprocessing_hash,
            "data_hash": data_hash,
            "comparison_hash": cls.comparison_hash(config, data_hash=data_hash),
        }

    @classmethod
    def comparison_hash_for_dataset(cls, config: ExperimentConfig, dataset_dir: Path) -> str | None:
        """Return the comparison group for a prepared dataset and run config."""
        return cls.hashes_for_dataset(config, dataset_dir).get("comparison_hash")

    @staticmethod
    def mlflow_experiment_name(origin: Literal["manual", "optuna"], comparison_hash: str | None) -> str:
        """Give manual runs and Optuna trials separate experiments for each group."""
        return f"{origin}/{comparison_hash or 'ungrouped'}"

    @staticmethod
    def study_id(comparison_hash: str, search_settings: dict[str, Any]) -> str:
        """Create the Optuna study ID from the comparison hash and search settings.

        The same pair returns the same ID so a later launch can reopen the study.
        """
        return _create_hash_from_settings({"comparison": comparison_hash, "search": search_settings})[:16]

    def create_training_run(self, config: ExperimentConfig) -> Path:
        """Return a new directory at training/<run.name>/<image_size>/<run_id>.

        Generate the run ID from a timestamp and a random suffix, then copy
        the source TOML into the directory as config.toml.
        """
        image_size = _get_image_size_from_config(config)
        source = config.source_path.expanduser().resolve()
        if not source.is_file():
            raise FileNotFoundError(f"Experiment config does not exist: {source}")

        run_root = self.output_root / "training" / _validate_directory_name(config.run.name)
        run_root /= str(image_size)
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_dir = run_root / f"{timestamp}_{uuid4().hex[:6]}"
        run_dir.mkdir(parents=True, exist_ok=False)
        copy2(source, run_dir / "config.toml")
        return run_dir

    def get_optuna_study_directory(self, comparison_hash: str, study_id: str) -> Path:
        """Return the path to one study under the configured Optuna output root."""
        group = self.optuna_root / _validate_directory_name(comparison_hash)
        return group / _validate_directory_name(study_id)

    def create_optuna_trial(
        self, comparison_hash: str, study_id: str, trial_number: int, config_toml: str
    ) -> Path:
        """Create <comparison_hash>/<study_id>/trial_<number> under the Optuna root.

        Write Optuna's generated TOML as config.toml and return the trial path.
        """
        study_dir = self.get_optuna_study_directory(comparison_hash, study_id)
        run_dir = study_dir / f"trial_{trial_number:05d}"
        run_dir.mkdir(parents=True, exist_ok=False)
        (run_dir / "config.toml").write_text(config_toml, encoding="utf-8")
        return run_dir

    def write_run_summary(
        self,
        run_dir: Path,
        result: RunSummary,
        *,
        config: ExperimentConfig | None = None,
        comparison_hash: str | None = None,
    ) -> Path:
        """Write and return the path to the run's result.json.

        Save the status, best validation loss and epoch, and relative checkpoint
        paths. With a config and dataset directory, save the preprocessing,
        data, and comparison hashes from the prepared dataset. A caller can
        supply the comparison hash when it has already selected a group.
        """
        run_dir = run_dir.resolve()
        summary = asdict(result)
        summary.update(preprocessing_hash=None, data_hash=None, comparison_hash=None)
        if result.dataset_dir is not None:
            dataset_dir = result.dataset_dir.resolve()
            summary["dataset_dir"] = str(dataset_dir)
            if config is not None:
                summary.update(self.hashes_for_dataset(config, dataset_dir))
        if comparison_hash is not None:
            summary["comparison_hash"] = comparison_hash
        for key in ("best_checkpoint", "last_checkpoint"):
            if summary[key] is not None:
                summary[key] = str(summary[key].resolve().relative_to(run_dir))

        summary_path = run_dir / "result.json"
        _save_json_atomically(summary_path, summary)
        return summary_path

    def list_runs(self, comparison_hash: str | None = None) -> list[dict[str, Any]]:
        """Return saved run summaries with their origin and run directory.

        Scan manual runs and Optuna trials, optionally filtering to one
        comparison group. Sort each group by lowest validation loss. Return
        checkpoint paths as Path objects, with None for unavailable weights.
        """
        runs = []
        summary_patterns = (
            ("manual", self.output_root / "training", "*/*/*/result.json"),
            ("optuna", self.optuna_root, "*/*/trial_*/result.json"),
        )
        for origin, root, pattern in summary_patterns:
            for summary_path in root.glob(pattern):
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                group = summary.get("comparison_hash")
                if origin == "optuna" and group is None:
                    group = summary_path.parents[2].name
                if comparison_hash is not None and group != comparison_hash:
                    continue

                run_dir = summary_path.parent.resolve()
                summary.update(comparison_hash=group, origin=origin, run_dir=run_dir)
                for key in ("best_checkpoint", "last_checkpoint"):
                    saved_path = summary[key]
                    checkpoint = run_dir / saved_path if saved_path is not None else None
                    summary[key] = checkpoint if checkpoint is not None and checkpoint.is_file() else None
                runs.append(summary)

        return sorted(runs, key=lambda run: (
            run["comparison_hash"] is None,
            run["comparison_hash"] or "",
            run["best_val_loss"] if run["best_val_loss"] is not None else float("inf"),
            run["run_dir"],
        ))

    def list_comparison_hashes(self) -> list[str]:
        """Return the sorted comparison hashes recorded for manual and Optuna runs."""
        return sorted({
            run["comparison_hash"] for run in self.list_runs()
            if run["comparison_hash"] is not None
        })

    def discard_optuna_trial_checkpoints(self, run_dir: Path) -> None:
        """Remove checkpoint files left by a failed Optuna trial."""
        run_dir = run_dir.resolve()
        trial_path = run_dir.relative_to(self.optuna_root.resolve())
        if len(trial_path.parts) != 3 or not run_dir.name.startswith("trial_"):
            raise ValueError(f"Expected an Optuna trial directory, got {run_dir}.")
        checkpoint_dir = run_dir / "checkpoints"
        for checkpoint in checkpoint_dir.glob("*.ckpt"):
            if not checkpoint.resolve().is_relative_to(checkpoint_dir):
                raise ValueError(f"Expected a checkpoint inside {checkpoint_dir}, got {checkpoint}.")
            checkpoint.unlink(missing_ok=True)

    def retain_best_optuna_checkpoints(self, comparison_hash: str, keep_best_n: int) -> list[Path]:
        """Keep the best N available Optuna checkpoints across a comparison group.

        Rank scored checkpoints from completed, pruned, and cancelled trials
        by validation loss. Remove other best checkpoints and clear their
        paths from the summaries. Return the retained paths in score order.
        """
        if keep_best_n < 0:
            raise ValueError("keep_best_n must be nonnegative.")
        group_dir = self.optuna_root / _validate_directory_name(comparison_hash)
        if not group_dir.exists():
            return []

        with (group_dir / ".checkpoints.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            eligible = []
            discard = []
            for summary_path in group_dir.glob("*/trial_*/result.json"):
                summary = json.loads(summary_path.read_text(encoding="utf-8"))
                saved_path = summary["best_checkpoint"]
                if saved_path is None:
                    continue
                run_dir = summary_path.parent.resolve()
                checkpoint = (run_dir / saved_path).resolve()
                if checkpoint.suffix != ".ckpt" or not checkpoint.is_relative_to(run_dir / "checkpoints"):
                    raise ValueError(f"Expected a .ckpt file in {run_dir / 'checkpoints'}.")
                entry = (summary_path, summary, checkpoint)
                scored = summary["best_val_loss"] is not None
                finished = summary["status"] in ("completed", "pruned", "cancelled")
                if scored and finished and checkpoint.is_file():
                    eligible.append(entry)
                else:
                    discard.append(entry)

            eligible.sort(key=lambda entry: (entry[1]["best_val_loss"], entry[0].stat().st_mtime_ns, entry[0]))
            for summary_path, summary, checkpoint in discard + eligible[keep_best_n:]:
                checkpoint.unlink(missing_ok=True)
                if summary["last_checkpoint"] == summary["best_checkpoint"]:
                    summary["last_checkpoint"] = None
                summary["best_checkpoint"] = None
                _save_json_atomically(summary_path, summary)
            return [checkpoint for _, _, checkpoint in eligible[:keep_best_n]]

    def load_model(self, run_dir: Path, checkpoint: Literal["best", "last"] = "best") -> ModelBundle:
        """Build a ModelBundle from config.toml and the best or last checkpoint.

        Use result.json to locate the checkpoint when available. Return the
        model in evaluation mode with its diffusion process, preprocessing
        information, configuration, and checkpoint metadata.
        """
        import torch

        from radio_diffusion.normalization import ImageIntensityTransform
        from radio_diffusion.training.train import build_diffusion, build_model

        if checkpoint not in ("best", "last"):
            raise ValueError("Choose the 'best' or 'last' checkpoint.")
        run_dir = run_dir.resolve()
        result_path = run_dir / "result.json"
        result = json.loads(result_path.read_text(encoding="utf-8")) if result_path.is_file() else {}
        saved_path = result.get(f"{checkpoint}_checkpoint", f"checkpoints/{checkpoint}.ckpt")
        if saved_path is None:
            raise FileNotFoundError(f"No {checkpoint} checkpoint recorded in {run_dir}.")
        checkpoint_path = (run_dir / saved_path).resolve()
        checkpoint_path.relative_to(run_dir)
        saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)

        config = load_config(run_dir / "config.toml")
        model = build_model(config)
        model.load_state_dict({
            name.removeprefix("model."): value for name, value in saved["state_dict"].items()
            if name.startswith("model.")
        })
        preprocessing = saved.get("MojaveDataModule", {}).get("normalization", {})
        normalization = config.data.normalization
        if preprocessing:
            normalization = NormalizationSettings(**preprocessing["settings"])

        return ModelBundle(
            model=model.eval(),
            diffusion=build_diffusion(config),
            config=config,
            normalizer=ImageIntensityTransform(normalization),
            dataset_metadata=preprocessing.get("dataset_metadata", {}),
            checkpoint_metadata={
                "path": checkpoint_path,
                "epoch": saved["epoch"] + 1,
                "global_step": saved["global_step"],
                "val_loss": result.get("best_val_loss") if checkpoint == "best" else None,
            },
        )

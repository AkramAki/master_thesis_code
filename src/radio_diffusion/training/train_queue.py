"""Run queued experiment configs through preflight or normal training."""

import argparse
from datetime import datetime
import os
from pathlib import Path
import sys
from time import monotonic
import traceback

from radio_diffusion.paths import get_path, load_env

load_env()

from lightning.pytorch.utilities.rank_zero import rank_zero_only

from radio_diffusion.load_config import ExperimentConfig, load_config
from radio_diffusion.training.dashboards import ensure_mlflow_tracking_uri
from radio_diffusion.training.preflight import run_config_preflight
from radio_diffusion.training.storage import RunSummary, StorageManager
from radio_diffusion.training.train import run_training


_QUEUE_RUN_DIR_ENV = "RADIO_DIFFUSION_QUEUE_RUN_DIR"
_QUEUE_RUN_INDEX_ENV = "RADIO_DIFFUSION_QUEUE_RUN_INDEX"
_LIGHTNING_LAUNCH_ENV = ("LOCAL_RANK", "NODE_RANK", "WORLD_SIZE", "MASTER_ADDR", "MASTER_PORT")


def read_queue(queue_path: str | Path) -> list[Path]:
    """Read config paths in order, relative to the queue file's directory."""
    queue_path = Path(queue_path).expanduser().resolve()
    if not queue_path.is_file():
        raise FileNotFoundError(f"Queue file does not exist: {queue_path}")

    config_paths = []
    for line_number, raw_line in enumerate(
        queue_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        config_entry = raw_line.split("#", maxsplit=1)[0].strip()
        if not config_entry:
            continue
        config_path = Path(config_entry).expanduser()
        if not config_path.is_absolute():
            config_path = queue_path.parent / config_path
        config_path = config_path.resolve()
        if not config_path.is_file():
            raise FileNotFoundError(
                f"Config on queue line {line_number} does not exist: {config_path}"
            )
        config_paths.append(config_path)

    if not config_paths:
        raise ValueError(f"Queue has no config paths: {queue_path}")
    return config_paths


@rank_zero_only
def log(message: str) -> None:
    """Print a timestamped queue message on rank zero."""
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    print(f"[{timestamp}] {message}", flush=True)


def _train_in_managed_directory(config: ExperimentConfig, index: int, record: dict[str, str]) -> None:
    """Share the run directory with the workers and save the main process's summary."""
    if rank_zero_only.rank != 0:
        run_dir = Path(os.environ[_QUEUE_RUN_DIR_ENV])
        run_training(config, run_dir=run_dir)
        return

    storage = StorageManager(get_path("OUTPUT_ROOT"))
    run_dir = storage.create_training_run(config).resolve()
    record["run_dir"] = str(run_dir)
    queue_environment = {_QUEUE_RUN_DIR_ENV: str(run_dir), _QUEUE_RUN_INDEX_ENV: str(index)}
    if config.tracking.enabled:
        queue_environment["MLFLOW_TRACKING_URI"] = ensure_mlflow_tracking_uri()
    # Lightning leaves launcher variables set when it starts its own workers.
    previous_environment = {
        name: os.environ.get(name) for name in (*queue_environment, *_LIGHTNING_LAUNCH_ENV)
    }
    os.environ.update(queue_environment)
    try:
        summary = run_training(config, run_dir=run_dir)
    except Exception:
        storage.write_run_summary(run_dir, RunSummary(status="failed"))
        raise
    finally:
        for name, value in previous_environment.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
    storage.write_run_summary(run_dir, summary, config=config)
    record["best_checkpoint"] = str(summary.best_checkpoint or "")
    record["last_checkpoint"] = str(summary.last_checkpoint or "")


def run_queued_experiment(
    config_path: Path, index: int, total: int, preflight: bool
) -> dict[str, str]:
    """Load and execute one config, retaining failures for the queue report."""
    started = monotonic()
    record = {
        "index": str(index),
        "config": str(config_path),
        "status": "running",
        "started_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "finished_at": "",
        "run_dir": "",
        "best_checkpoint": "",
        "last_checkpoint": "",
        "error": "",
        "elapsed": "",
    }
    mode = "PREFLIGHT" if preflight else "START"
    log(f"[{index}/{total}] {mode} {config_path}")

    try:
        config = load_config(config_path)
        if preflight:
            report = run_config_preflight(config)
            record["status"] = "preflight_passed" if report["success"] else "preflight_failed"
            record["error"] = report["error"] or ""
        else:
            _train_in_managed_directory(config, index, record)
            record["status"] = "completed"
    except Exception as exc:
        record["status"] = "preflight_failed" if preflight else "failed"
        record["error"] = str(exc)
        log(traceback.format_exc().rstrip())

    record["finished_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    record["elapsed"] = f"{monotonic() - started:.1f}s"
    label = record["status"].replace("_", " ").upper()
    log(f"[{index}/{total}] {label} {config_path}")
    if record["status"] in ("failed", "preflight_failed"):
        log("Continuing to the next config.")
    return record


def _print_queue_report(records: list[dict[str, str]], preflight: bool) -> int:
    """Print the final queue summary and return its exit code."""
    passed = 0
    log("Preflight report" if preflight else "Queue report")
    for record in records:
        succeeded = record["status"] in ("completed", "preflight_passed")
        passed += int(succeeded)
        status = "PASS" if succeeded else "FAIL"
        log(f"{record['index']}. {Path(record['config']).name}: {status} ({record['elapsed']})")
        if record["run_dir"]:
            log(f"   Run directory: {record['run_dir']}")
        if record["error"]:
            log(f"   {record['error']}")
    total = len(records)
    mode = "Preflight" if preflight else "Queue"
    description = "configs passed" if preflight else "runs completed"
    log(f"{mode} finished: {passed}/{total} {description}; {total - passed} failed.")
    return 0 if passed == total else 1


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    """Read the command-line options and validate the queue paths."""
    parser = argparse.ArgumentParser(
        description="Run experiment configs one at a time in queue-file order."
    )
    parser.add_argument(
        "queue_file",
        type=Path,
        help="Text file with one TOML config path per line.",
    )
    parser.add_argument(
        "--preflight",
        action="store_true",
        help="Run one GPU training step per config with synthetic batches, then exit.",
    )
    args = parser.parse_args(argv)
    try:
        args.config_paths = read_queue(args.queue_file)
    except (FileNotFoundError, ValueError) as exc:
        parser.error(str(exc))
    return args


def main(argv: list[str] | None = None) -> int:
    """Run each queued config in the selected mode and summarize the results."""
    args = _parse_args(argv)
    records = []
    total = len(args.config_paths)
    # Lightning reruns the queue command in each worker. The workers inherit
    # the active entry index and run directory so they can rejoin the right run.
    worker_index = os.environ.get(_QUEUE_RUN_INDEX_ENV) if rank_zero_only.rank != 0 else None
    for index, config_path in enumerate(args.config_paths, start=1):
        if worker_index is None or worker_index == str(index):
            records.append(run_queued_experiment(config_path, index, total, args.preflight))
    return _print_queue_report(records, args.preflight)


if __name__ == "__main__":
    sys.exit(main())

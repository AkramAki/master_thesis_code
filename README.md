# Radio Diffusion

Diffusion-model experiments for radio astronomy with PyTorch Lightning.
MOJAVE FITS images are cropped into tensors for training; MNIST supports
initial exploration.

| Code | Purpose |
|---|---|
| `data/` | Preprocessing, datasets, and data loaders |
| `models/unet.py` | Time-conditioned U-Net architectures |
| `diffusion/ddpm.py` | Forward diffusion and reverse sampling |
| `training/` | Training steps, losses, callbacks, and tracking |
| `experiment.py` | Config loading, component construction, and checkpoint loading |
| `review.py` | Saved-run discovery, inference, and comparison plots |

These modules live under `src/radio_diffusion/`.
[Notebooks](notebooks/) provide interactive exploration and saved-run review.
The [structure plan](docs/structure-plan.md) describes the project boundaries.

## Setup

The environment setup supports Linux and defaults to Python 3.12:

```bash
make create-env REPOS_DIR="$HOME/GitRepos"
mamba activate radio-dev
```

This installs the related RadioNets repositories, JupyterLab,
`catppuccin-jupyterlab`, and the repository's `nbstripout` filter.
The radiosim checkout requires `git switch fix_output_path`.
`PYTHON_VERSION=3.x` overrides the Python version; `make help` lists environment
options.

Package installation in an existing Python 3.11+ environment:

```bash
python -m pip install -e .
```

## Training

The training commands run from the repository root in the project environment.
`OUTPUT_ROOT` sets the run output directory. MOJAVE preprocessing reads
`MOJAVE_FITS_DIR` and `MOJAVE_UV_DIR` and saves crops under `MOJAVE_DATA_ROOT`.
These paths can be set in `.env`.

### Training queue

Each model run uses an experiment TOML, such as
[`configs/experiment.toml`](configs/experiment.toml). `run.name` groups runs
of the same model. The queue reads one TOML path per line, relative to the
queue file, and trains one config at a time. `devices` in `[trainer]` can
assign multiple GPUs to each run.

```bash
python -m radio_diffusion.training.train_queue configs/train_queue.txt
```

`--preflight` runs one synthetic GPU training step per config and exits
before dataset loading and MLflow tracking.

Run directories are created at
`OUTPUT_ROOT/training/<run.name>/<image_size>/<run_id>/`. Each contains the
TOML, run summary, model summary, and checkpoints. Periodic samples are saved
when enabled. `best.ckpt` follows the lowest validation loss, and `last.ckpt`
holds the most recent saved training state. CSV metrics are saved under `logs/`.

### Optuna

The fixed config, parameter choices, GPU pool, and checkpoint retention limit
are defined in [`optuna_search.py`](src/radio_diffusion/training/optuna_search.py).
By default, the search starts one worker per GPU in `SEARCH["gpus"]`.
A single-worker search on visible GPU 0 can be started with this command.

```bash
python -m radio_diffusion.training.optuna_search --study dit-search --gpu 0 --trials 2
```

`--trials` limits new trials per worker. `--hours` limits when new trials
can start, and active trials can finish afterward. Repeat the launch with
the same search settings and journal to continue the study.

By default, the journal is at `OUTPUT_ROOT/optuna/optuna.journal`. Each study
stores its trial configs and summaries under
`OUTPUT_ROOT/optuna/<comparison_hash>/<study_id>/`. `best.toml` can be added
to the training queue. `KEEP_BEST_N` sets how many Optuna checkpoints are
kept per comparison group across studies.

## Dashboards

Optuna requires MLflow. Manual training uses MLflow when tracking is enabled.
The tracking extra installs the dependency.

```bash
python -m pip install -e '.[tracking]'
```

```toml
[tracking]
enabled = true
```

The queue starts or reuses MLflow for tracking-enabled runs. An Optuna launch
starts or reuses MLflow and Optuna Dashboard. `MLFLOW_TRACKING_URI` can point
training at an existing tracking server.

Both dashboards can also be started, checked, and stopped independently.

```bash
python -m radio_diffusion.training.dashboards mlflow
python -m radio_diffusion.training.dashboards optuna

python -m radio_diffusion.training.dashboards mlflow --status
python -m radio_diffusion.training.dashboards optuna --status

python -m radio_diffusion.training.dashboards mlflow --stop
python -m radio_diffusion.training.dashboards optuna --stop
```

The dashboards keep running after training. MLflow prefers port `5000` and
Optuna Dashboard prefers `8080`. If the preferred port is occupied, the
launcher picks a free port and prints its URL and SSH forwarding command.
For a remote training host, the forwarding command runs on the machine with
the browser.

MLflow stores its SQLite database and uploaded artifacts in `outputs/mlflow/`
by default. `MLFLOW_DATA_DIR` sets a different directory for training and
dashboard commands. The dashboard command also accepts `--data-dir`.
For an Optuna search using `--storage`, pass the same path to the dashboard
with `--journal`.

Manual runs and Optuna trials appear in separate MLflow experiments named
`manual/<comparison_hash>` and `optuna/<comparison_hash>`. MLflow records
metrics, TOMLs, and sample PNGs and JSON manifests. Checkpoints and sample
tensors stay in the local run directories.

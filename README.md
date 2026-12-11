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
| `load_config.py` | Experiment config loading and validation |
| `training/storage.py` | Run discovery and checkpoint loading |

These modules live under `src/radio_diffusion/`.
[Notebooks](notebooks/) provide interactive exploration. [Compare models](notebooks/compare_models.ipynb) loads saved checkpoints and generates paired samples.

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

Run from the repo root in the project environment. Set `OUTPUT_ROOT`,
`MOJAVE_FITS_DIR`, `MOJAVE_UV_DIR`, and `MOJAVE_DATA_ROOT` in `.env`.

### Training queue

Add one TOML path per line to `configs/train_queue.txt`, relative to `configs/`.
The queue trains one config at a time. Set `devices` in `[trainer]` to use
multiple GPUs per run. See [`configs/experiment.toml`](configs/experiment.toml).

```bash
python -m radio_diffusion.training.train_queue configs/train_queue.txt
```

Check one synthetic GPU training step per config before a full run.

```bash
python -m radio_diffusion.training.train_queue configs/train_queue.txt --preflight
```

### Optuna

Start new trials for up to six hours with one worker per configured GPU.
Edit `CONFIG`, `SEARCH_SPACE`, or `SEARCH["gpus"]` in
[`optuna_search.py`](src/radio_diffusion/training/optuna_search.py).

```bash
python -m radio_diffusion.training.optuna_search --study dit-search --hours 6
```

Run up to two trials on GPU 0.

```bash
python -m radio_diffusion.training.optuna_search --study dit-search --gpu 0 --trials 2
```

Repeat with the same search settings and journal to continue a study. Add the
study’s `best.toml` to the queue to train the winning config.

## Dashboards

Install MLflow for Optuna or tracked queue runs.

```bash
python -m pip install -e '.[tracking]'
```

The queue starts MLflow when tracking is enabled in the run TOML. Optuna
starts both dashboards automatically.

```toml
[tracking]
enabled = true
```

Start the dashboards manually.

```bash
python -m radio_diffusion.training.dashboards mlflow
python -m radio_diffusion.training.dashboards optuna
```

Show the running URLs and SSH forwarding commands.

```bash
python -m radio_diffusion.training.dashboards mlflow --status
python -m radio_diffusion.training.dashboards optuna --status
```

Stop the dashboards after training.

```bash
python -m radio_diffusion.training.dashboards mlflow --stop
python -m radio_diffusion.training.dashboards optuna --stop
```

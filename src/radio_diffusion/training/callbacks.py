"""Callbacks for reviewing generated samples during training."""

import json
from math import cos, isfinite, radians, sin
from pathlib import Path

import torch
from lightning.pytorch import Callback, Trainer
from lightning.pytorch import LightningModule
from lightning.pytorch.loggers import MLFlowLogger
from lightning.pytorch.utilities.rank_zero import rank_zero_warn
from matplotlib.colors import AsinhNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D

from radio_diffusion.data.mojave_metadata import image_jet_orientation_deg
from radio_diffusion.data.preprocess_mojave import PREPROCESSING_SETTINGS
from radio_diffusion.diffusion.edm import EDMDiffusion
from radio_diffusion.load_config import SamplesSettings
from radio_diffusion.utils import plotting


_CONDITIONING_COLOR = "#62d8ef"
_ESTIMATE_COLOR = "#ffd07d"


class SampleGridCallback(Callback):
    """Save fixed-seed plain and annotated grids and denoising trajectories.

    Conditioning is either explicit scalar/list values or seeded complete rows
    drawn once from the training split. Every artifact uses the same generated
    batch. Final images use physical intensities and denoising snapshots use
    model intensities. Local generators preserve the training RNG state.
    """

    def __init__(
        self,
        output_dir: str | Path,
        settings: SamplesSettings,
        conditioning_params: list[str] | None = None,
    ) -> None:
        super().__init__()
        if settings.shape is None or settings.seed is None:
            raise ValueError("Sample callback settings require a resolved shape and seed.")

        self.output_dir = Path(output_dir)
        self.settings = settings
        self.shape = tuple(settings.shape)
        self.seed = settings.seed
        self.conditioning_params = tuple(conditioning_params or ())
        conditioning = settings.conditioning
        self.conditioning_mode = conditioning.mode if conditioning is not None else "manual"
        self.conditioning_seed = (
            conditioning.seed if conditioning is not None and conditioning.seed is not None
            else self.seed
        )
        self.conditioning_values = dict(conditioning.values) if conditioning is not None else {}
        if not self.conditioning_params:
            if conditioning is not None:
                rank_zero_warn(
                    "Omitting samples.conditioning because no model conditioning fields are active.",
                    stacklevel=1,
                )
            self.conditioning_mode = "unconditional"
            self.conditioning_values = {}
        elif self.conditioning_mode == "manual" and self.saves_grids:
            if set(self.conditioning_values) != set(self.conditioning_params):
                raise ValueError(
                    "Manual samples.conditioning must supply exactly these fields: "
                    + ", ".join(self.conditioning_params)
                )
        self._conditioning_batch: dict | None = None

    @property
    def saves_grids(self) -> bool:
        settings = self.settings
        return settings.enabled and (
            settings.save_final_grid or settings.save_denoising_grids or settings.save_overlay_grid
        )

    def _prepare_conditioning(self, trainer: Trainer) -> None:
        if self._conditioning_batch is not None:
            return
        if self.conditioning_mode == "auto":
            data = trainer.datamodule
            if data is None or not hasattr(data, "sample_conditioning"):
                raise ValueError("Automatic sample conditioning requires a training data module.")
            self._conditioning_batch = data.sample_conditioning(
                self.shape[0], self.conditioning_seed
            )
            return

        metadata = {}
        for field, configured in self.conditioning_values.items():
            try:
                value = torch.as_tensor(configured)
            except (TypeError, ValueError, RuntimeError) as error:
                raise ValueError(
                    f"Sample conditioning {field!r} must be numerical or boolean."
                ) from error
            if value.ndim == 0:
                value = value.expand(self.shape[0]).clone()
            if value.is_complex() or tuple(value.shape) != (self.shape[0],):
                raise ValueError(
                    f"Sample conditioning {field!r} must be a scalar or a list "
                    f"of exactly {self.shape[0]} values."
                )
            if not torch.isfinite(value).all():
                raise ValueError(f"Sample conditioning {field!r} must contain finite values.")
            metadata[field] = value
        self._conditioning_batch = {
            "metadata": metadata,
            "metadata_mask": {
                field: torch.ones(self.shape[0], dtype=torch.bool) for field in metadata
            },
            "source_observations": [None] * self.shape[0],
        }

    def on_fit_start(self, trainer: Trainer, pl_module: LightningModule) -> None:
        del pl_module
        if trainer.is_global_zero and self.saves_grids:
            self._prepare_conditioning(trainer)

    def _sample_records(self) -> list[dict]:
        batch = self._conditioning_batch
        return [
            {
                "sample_id": f"S{index + 1:02d}",
                "conditioning": {
                    field: value[index].item() for field, value in batch["metadata"].items()
                },
                "validity": {
                    field: bool(value[index])
                    for field, value in batch["metadata_mask"].items()
                },
                "source_observation": batch["source_observations"][index],
            }
            for index in range(self.shape[0])
        ]

    def _measure_sample_overlays(self, samples: torch.Tensor, records: list[dict]) -> None:
        """Measure generated jet angles on the conditioning observations' grids."""
        reference_metadata = {}
        for sample, record in zip(samples, records, strict=True):
            source = record["source_observation"]
            if source and source not in reference_metadata:
                saved = torch.load(source, map_location="cpu", weights_only=True)
                reference_metadata[source] = (
                    saved["metadata"] if tuple(saved["image"].shape[-2:]) == tuple(sample.shape[-2:]) else {}
                )
            reference = reference_metadata.get(source, {})
            geometry = reference.get("spatial_geometry")
            if geometry is not None:
                coordinates = plotting.mojave_coordinates(geometry)
                geometry = {
                    "reference_pixel_xy": coordinates.reference_pixel_xy,
                    "pixel_to_east_north_mas": coordinates.pixel_to_units,
                }

            rms = reference.get("noise_rms_jy_per_beam")
            rms = float(rms) if rms is not None and isfinite(rms) and rms > 0 else None

            pa = None
            if geometry is not None and rms is not None:
                estimate = image_jet_orientation_deg(
                    sample, geometry, rms, PREPROCESSING_SETTINGS.jet_orientation,
                )
                if isfinite(estimate):
                    pa = estimate
            record["overlay"] = {
                "spatial_geometry": geometry,
                "geometry_source": "reference_observation" if geometry is not None else None,
                "noise_rms_jy_per_beam": rms,
                "image_jet_pa_deg": pa,
            }

    def on_validation_epoch_end(
        self,
        trainer: Trainer,
        pl_module: LightningModule,
    ) -> None:
        epoch_number = trainer.current_epoch + 1
        settings = self.settings
        if (
            trainer.sanity_checking
            or epoch_number % settings.every_n_epochs != 0
            or not trainer.is_global_zero
            or not self.saves_grids
        ):
            return

        self.output_dir.mkdir(parents=True, exist_ok=True)
        operation = "generating images"
        try:
            samples, snapshots, stage_steps, use_masks = self._generate_samples(trainer, pl_module)
            operation = "restoring physical intensities"
            samples, normalization = self._restore_sample_scale(trainer, samples)
            records = self._sample_records()
            if settings.save_overlay_grid:
                operation = "measuring sample overlays"
                self._measure_sample_overlays(samples, records)
        except (ValueError, RuntimeError) as error:
            raise ValueError(
                f"During sampling at epoch {epoch_number}, training step {trainer.global_step}: "
                f"{operation} failed. {error}"
            ) from error
        filename = f"epoch={epoch_number:04d}-step={trainer.global_step:08d}"
        torch.save(samples, self.output_dir / f"{filename}.pt")
        diffusion = pl_module.diffusion
        sampling_sigmas = (
            diffusion.sampling_sigmas(pl_module.device, dtype=pl_module.dtype).tolist()
            if isinstance(diffusion, EDMDiffusion) else None
        )
        grid_paths = self._save_sample_grids(
            samples, snapshots, records, filename, epoch_number,
            stage_steps, diffusion.num_steps, use_masks, sampling_sigmas=sampling_sigmas,
        )
        manifest_path = self._write_sample_manifest(
            trainer, pl_module, filename, records, stage_steps, use_masks, normalization, grid_paths,
            sampling_sigmas=sampling_sigmas,
        )
        print(
            f"Saved {self.shape[0]} samples for epoch {epoch_number}: {self.output_dir}\n"
            f"Final grid: {settings.save_final_grid}, overlay grid: {settings.save_overlay_grid}, "
            f"denoising grids: {settings.save_denoising_grids}",
            flush=True,
        )
        self._log_artifacts(trainer, [manifest_path, *grid_paths])

    def _generate_samples(self, trainer: Trainer, pl_module: LightningModule):
        """Generate samples and retain denoising snapshots in model coordinates."""
        device = pl_module.device
        total_steps = pl_module.diffusion.num_steps
        stage_steps = sorted({round(total_steps * index / 3) for index in range(4)})
        snapshots = {}
        self._prepare_conditioning(trainer)
        batch = self._conditioning_batch

        def capture_snapshot(completed_steps: int, images: torch.Tensor) -> None:
            if completed_steps in stage_steps:
                snapshots[completed_steps] = images.detach().cpu().clone()

        use_masks = getattr(pl_module.model, "use_validity_masks", False)
        samples = pl_module.diffusion.sample(
            model=pl_module.model,
            shape=self.shape,
            device=device,
            metadata=batch["metadata"] or None,
            metadata_mask=(batch["metadata_mask"] if use_masks else None),
            generator=torch.Generator(device=device).manual_seed(self.seed),
            on_step=capture_snapshot if self.settings.save_denoising_grids else None,
        )

        return samples.detach().cpu(), snapshots, stage_steps, use_masks

    def _restore_sample_scale(self, trainer: Trainer, samples: torch.Tensor):
        """Use the data module's mapping and physical per-image conditioning."""
        normalizer = getattr(trainer.datamodule, "normalizer", None)
        if normalizer is None:
            return samples, None
        metadata = {**trainer.datamodule.dataset_metadata, **self._conditioning_batch["metadata"]}
        return normalizer.inverse(samples, metadata), trainer.datamodule.state_dict()["normalization"]

    def _write_sample_manifest(
        self, trainer, pl_module, filename, records, stage_steps, use_masks, normalization, grid_paths,
        *, sampling_sigmas: list[float] | None = None,
    ) -> Path:
        """Record the actual inverse mapping alongside physical final samples."""
        manifest_path = self.output_dir / f"{filename}.json"
        manifest = {
            "epoch": trainer.current_epoch + 1,
            "global_step": trainer.global_step,
            "noise_seed": self.seed,
            "conditioning_mode": self.conditioning_mode,
            "conditioning_seed": self.conditioning_seed,
            "use_validity_masks": use_masks,
            "total_diffusion_steps": pl_module.diffusion.num_steps,
            "denoising_completed_steps": stage_steps if self.settings.save_denoising_grids else [],
            "eligible_observations": self._conditioning_batch.get("eligible_observations"),
            "with_replacement": self._conditioning_batch.get("with_replacement", False),
            "normalization": normalization,
            "sample_coordinate_space": "physical",
            "denoising_coordinate_space": "model",
            "sample_tensor": f"{filename}.pt",
            "figures": [path.relative_to(self.output_dir).as_posix() for path in grid_paths],
            "samples": records,
        }
        if sampling_sigmas is not None:
            manifest.update(sampler="heun", sampling_sigmas=sampling_sigmas)
        manifest_path.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n")
        return manifest_path

    def _save_sample_grids(
        self, samples, snapshots, records, filename, epoch_number,
        stage_steps, total_steps, use_masks,
        *, sampling_sigmas: list[float] | None = None,
    ) -> list[Path]:
        """Render the selected views of one generated batch."""
        settings = self.settings
        conditioning_title = (
            "Unconditional" if not self.conditioning_params
            else f"Conditioning: {self.conditioning_mode}; validity masks: "
            + ("on" if use_masks else "off")
        )
        grid_paths = []
        for annotated, enabled in ((False, settings.save_final_grid), (True, settings.save_overlay_grid)):
            if not enabled:
                continue
            view = "sample overlays" if annotated else "final samples"
            suffix = "-overlays" if annotated else ""
            figure, axes = plotting.plot_grid(
                samples, nrow=settings.nrow, title=f"Epoch {epoch_number} — {view}\n{conditioning_title}",
                sample_labels=[record["sample_id"] for record in records],
                colorbar_label="Brightness (Jy/beam)",
            )
            for ax, record in zip(axes.flat, records):
                if annotated:
                    self._draw_sample_overlays(ax, record)
                else:
                    self._apply_sample_geometry(ax, record)
            if annotated:
                plotting.overlay_legend(
                    figure,
                    [
                        plotting.OverlayGlyph.from_shape("arrow", color="#42536a"),
                        plotting.OverlayGlyph.from_shape("arc", color="#42536a"),
                        Line2D([], [], color=_CONDITIONING_COLOR, linestyle="dashed", linewidth=2),
                        Line2D([], [], color=_ESTIMATE_COLOR, linewidth=2),
                    ],
                    ["Jet PA", "Radial extent", "Conditioning", "Image estimate"],
                    loc="outside lower center", ncols=4, frameon=False,
                )
            path = self.output_dir / f"{filename}{suffix}.png"
            self._save_figure(figure, path)
            grid_paths.append(path)
        if settings.save_denoising_grids:
            grid_paths.extend(self._save_denoising_grids(
                snapshots, filename, records, epoch_number,
                conditioning_title, stage_steps, total_steps,
                sampling_sigmas=sampling_sigmas,
            ))
        return grid_paths

    @staticmethod
    def _apply_sample_geometry(ax, record: dict) -> None:
        geometry = record.get("overlay", {}).get("spatial_geometry")
        if geometry is not None:
            plotting.mojave_coordinates(geometry).apply(ax)

    @staticmethod
    def _draw_sample_overlays(ax, record: dict) -> None:
        """Draw available jet marks and show missing measurements in the panel key."""
        results = record["overlay"]
        geometry = results["spatial_geometry"]
        overlays = plotting.ImageOverlay(plotting.mojave_coordinates(geometry)) if geometry is not None else None
        conditioning = record["conditioning"]
        validity = record["validity"]
        condition_pa = conditioning.get("jet_pa_deg") if validity.get("jet_pa_deg") else None
        extent = conditioning.get("jet_radial_extent_mas") if validity.get("jet_radial_extent_mas") else None
        if extent is not None and extent <= 0:
            extent = None
        estimated_pa = results["image_jet_pa_deg"]

        handles, labels = [], []
        for pa, color, linestyle in (
            (condition_pa, _CONDITIONING_COLOR, "dashed"),
            (estimated_pa, _ESTIMATE_COLOR, "solid"),
        ):
            if pa is not None and overlays is not None:
                angle = radians(pa)
                arrow = overlays.arrow(
                    (0, 0), (1.45 * sin(angle), 1.45 * cos(angle)),
                    color=color, linestyle=linestyle,
                )
                overlays.append(arrow)
                glyph = arrow.glyph
            else:
                glyph = plotting.OverlayGlyph.from_shape("arrow", color=color, linestyle=linestyle)
            handles.append(glyph)
            labels.append(f"{pa:.0f}°" if pa is not None else "—")

        if condition_pa is not None and extent is not None and overlays is not None:
            arc = overlays.arc(
                (0, 0), extent, angle_deg=90 - condition_pa, delta_angle_deg=20,
                color=_CONDITIONING_COLOR, linestyle="dashed",
            )
            overlays.append(arc)
            extent_glyph = arc.glyph
        else:
            extent_glyph = plotting.OverlayGlyph.from_shape("arc", color=_CONDITIONING_COLOR, linestyle="dashed")
        handles.append(extent_glyph)
        labels.append(f"{extent:.2f} mas" if extent is not None else "—")
        if overlays is not None:
            overlays.overlay(ax)

        direction = estimated_pa if estimated_pa is not None else condition_pa
        key_location = "upper right" if direction is not None and cos(radians(direction)) < 0 else "lower right"
        plotting.overlay_legend(
            ax, handles, labels, loc=key_location, ncols=2, fontsize=8,
            labelcolor="white", facecolor="#172031", edgecolor="#99a5b6",
            framealpha=0.92, handlelength=1.6, handletextpad=0.3,
            columnspacing=0.75, labelspacing=0.25,
        )

    def _save_denoising_grids(
        self, snapshots, filename, records, epoch_number,
        conditioning_title, stage_steps, total_steps,
        *, sampling_sigmas: list[float] | None = None,
    ) -> list[Path]:
        """Save four-sample groups without inverse-transforming noisy states."""
        progress_dir = self.output_dir / "denoising" / filename
        column_labels = [
            (
                "Initial noise" if step == 0 else "Final" if step == total_steps
                else f"{total_steps - step} noise steps remaining"
            ) + f"\n{step}/{total_steps} reverse steps"
            for step in stage_steps
        ]
        if sampling_sigmas is not None:
            column_labels = [
                f"{label}\nσ = {sampling_sigmas[step]:.3g}"
                for step, label in zip(stage_steps, column_labels)
            ]
        grid_paths = []
        for start in range(0, self.shape[0], 4):
            stop = min(start + 4, self.shape[0])
            trajectory = torch.stack([snapshots[step][start:stop] for step in stage_steps], dim=1)
            path = progress_dir / f"samples={start + 1:02d}-{stop:02d}.png"
            figure, axes = plotting.plot_grid(
                trajectory.flatten(0, 1), nrow=len(stage_steps),
                title=(
                    f"Epoch {epoch_number} — samples {start + 1}–{stop} denoising\n"
                    f"{conditioning_title}"
                ),
                row_labels=[record["sample_id"] for record in records[start:stop]],
                column_labels=column_labels,
                cmap="gray", norm=AsinhNorm(linear_width=0.3), colorbar_label="Model intensity",
            )
            for row, record in zip(axes, records[start:stop]):
                for ax in row:
                    row_label = ax.get_ylabel()
                    self._apply_sample_geometry(ax, record)
                    if row_label:
                        ax.set_ylabel(row_label, rotation=0, ha="right", va="center", labelpad=12, fontsize=8)
            self._save_figure(figure, path)
            grid_paths.append(path)
        return grid_paths

    @staticmethod
    def _save_figure(figure: Figure, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        try:
            figure.savefig(path, dpi=120)
        finally:
            figure.clear()

    def _log_artifacts(self, trainer: Trainer, grid_paths: list[Path]) -> None:
        """Upload the same locally saved artifacts when MLflow logging is active."""
        for logger in trainer.loggers:
            if isinstance(logger, MLFlowLogger):
                for path in grid_paths:
                    relative_parent = path.parent.relative_to(self.output_dir)
                    artifact_path = (Path("samples") / relative_parent).as_posix()
                    logger.experiment.log_artifact(
                        logger.run_id, str(path), artifact_path=artifact_path,
                    )

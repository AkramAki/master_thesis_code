"""Continuous-noise EDM training and deterministic Heun sampling."""

import math
from collections.abc import Callable

import torch
from torch import nn


class EDMDiffusion(nn.Module):
    """Apply EDM preconditioning around an image-shaped backbone prediction.

    The defaults follow Vičánek Martínez et al. (2024). Training draws noise
    levels from a log-normal distribution. The sampling bounds and step count
    define the discretization used by the Heun solver.
    """

    def __init__(
        self,
        *,
        sigma_data: float = 0.5,
        p_mean: float = -2.5,
        p_std: float = 1.8,
        num_steps: int = 25,
        sigma_min: float = 0.002,
        sigma_max: float = 80.0,
        rho: float = 7.0,
    ) -> None:
        super().__init__()
        if not math.isfinite(sigma_data) or sigma_data <= 0:
            raise ValueError("sigma_data must be finite and positive.")
        if not math.isfinite(p_mean) or not math.isfinite(p_std) or p_std <= 0:
            raise ValueError("p_mean must be finite and p_std finite and positive.")
        if type(num_steps) is not int or num_steps < 2:
            raise ValueError("num_steps must be an integer of at least two.")
        if not 0 < sigma_min < sigma_max < math.inf:
            raise ValueError("Sampling requires 0 < sigma_min < sigma_max < infinity.")
        if not math.isfinite(rho) or rho <= 0:
            raise ValueError("rho must be finite and positive.")

        self.sigma_data = sigma_data
        self.p_mean = p_mean
        self.p_std = p_std
        self.num_steps = num_steps
        self.sigma_min = sigma_min
        self.sigma_max = sigma_max
        self.rho = rho

    @staticmethod
    def _calculation_dtype(dtype: torch.dtype) -> torch.dtype:
        return torch.float64 if dtype == torch.float64 else torch.float32

    def _image_sigmas(self, images: torch.Tensor, sigmas: torch.Tensor) -> torch.Tensor:
        if images.ndim != 4 or not images.is_floating_point():
            raise ValueError("images must be floating-point and shaped [B, C, H, W].")
        if sigmas.shape != (images.shape[0],) or not sigmas.is_floating_point():
            raise ValueError("sigmas must be floating-point and shaped [B].")
        return sigmas.to(device=images.device, dtype=self._calculation_dtype(images.dtype))

    def _coefficients(self, image_sigmas: torch.Tensor) -> tuple[torch.Tensor, ...]:
        scale = torch.hypot(image_sigmas, image_sigmas.new_tensor(self.sigma_data))
        c_in = scale.reciprocal()
        data_ratio = self.sigma_data * c_in
        c_skip = data_ratio.square()
        c_out = image_sigmas * data_ratio
        return c_in, c_skip, c_out

    def sample_sigmas(
        self,
        images: torch.Tensor,
        *,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Draw one positive training noise level per image."""
        log_sigmas = torch.randn(
            images.shape[0],
            device=images.device,
            dtype=self._calculation_dtype(images.dtype),
            generator=generator,
        )
        return (self.p_mean + self.p_std * log_sigmas).exp()

    def add_noise(
        self,
        images: torch.Tensor,
        sigmas: torch.Tensor,
        noise: torch.Tensor | None = None,
        *,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return the corrupted images and the unscaled standard normal noise."""
        sigmas = self._image_sigmas(images, sigmas)
        if noise is None:
            noise = torch.randn(
                images.shape, device=images.device, dtype=sigmas.dtype, generator=generator
            )
        else:
            self._validate_prediction(images, noise, "noise")
        return images + sigmas[:, None, None, None] * noise, noise

    def precondition_inputs(
        self, noisy_images: torch.Tensor, sigmas: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return scaled images and noise labels for strictly positive sigmas."""
        sigmas = self._image_sigmas(noisy_images, sigmas)
        c_in, _, _ = self._coefficients(sigmas[:, None, None, None])
        return c_in * noisy_images, sigmas.log() / 4

    def training_target(
        self, images: torch.Tensor, sigmas: torch.Tensor, noise: torch.Tensor
    ) -> torch.Tensor:
        """Return the backbone target whose MSE equals the EDM weighted loss."""
        sigmas = self._image_sigmas(images, sigmas)[:, None, None, None]
        self._validate_prediction(images, noise, "noise")
        c_in, _, _ = self._coefficients(sigmas)
        # Expand the target in terms of clean images and noise to avoid
        # subtracting nearly equal images at small sigma.
        return (sigmas * c_in) * (images / self.sigma_data) - (self.sigma_data * c_in) * noise

    def estimate_clean_image(
        self, noisy_images: torch.Tensor, sigmas: torch.Tensor, prediction: torch.Tensor
    ) -> torch.Tensor:
        """Convert a backbone prediction to a clean image in model coordinates."""
        sigmas = self._image_sigmas(noisy_images, sigmas)[:, None, None, None]
        self._validate_prediction(noisy_images, prediction, "prediction")
        _, c_skip, c_out = self._coefficients(sigmas)
        return c_skip * noisy_images + c_out * prediction

    def clean_image_residual(
        self,
        images: torch.Tensor,
        sigmas: torch.Tensor,
        noise: torch.Tensor,
        prediction: torch.Tensor,
    ) -> torch.Tensor:
        """Return the clean-image error accurately even at small noise levels."""
        self._validate_prediction(images, prediction, "prediction")
        target = self.training_target(images, sigmas, noise)
        sigma_image = self._image_sigmas(images, sigmas)[:, None, None, None]
        _, _, c_out = self._coefficients(sigma_image)
        return c_out * (prediction - target)

    @staticmethod
    def _validate_prediction(
        images: torch.Tensor, prediction: torch.Tensor, name: str
    ) -> None:
        if (
            prediction.shape != images.shape
            or prediction.device != images.device
            or not prediction.is_floating_point()
        ):
            raise ValueError(f"{name} must be floating-point and match the image shape and device.")

    def sampling_sigmas(
        self,
        device: torch.device | str | None = None,
        *,
        dtype: torch.dtype = torch.float32,
    ) -> torch.Tensor:
        """Return one sigma per solver state, including the terminal zero."""
        sigmas = torch.linspace(
            self.sigma_max ** (1 / self.rho),
            self.sigma_min ** (1 / self.rho),
            self.num_steps,
            device=device,
            dtype=self._calculation_dtype(dtype),
        ).pow(self.rho)
        sigmas[0] = self.sigma_max
        sigmas[-1] = self.sigma_min
        return torch.cat((sigmas, sigmas.new_zeros(1)))

    @staticmethod
    def _sampling_conditioning(
        model: nn.Module,
        device: torch.device,
        metadata: dict[str, torch.Tensor] | None,
        metadata_mask: dict[str, torch.Tensor] | None,
    ) -> dict[str, dict[str, torch.Tensor]]:
        if not getattr(model, "supports_conditioning", False):
            return {}

        values = {field: value.to(device=device) for field, value in (metadata or {}).items()}
        kwargs = {"metadata": values}
        if getattr(model, "use_validity_masks", False):
            kwargs["metadata_mask"] = (
                {field: torch.ones_like(value, dtype=torch.bool) for field, value in values.items()}
                if metadata_mask is None
                else {field: mask.to(device=device) for field, mask in metadata_mask.items()}
            )
        return kwargs

    @torch.no_grad()
    def sample(
        self,
        model: nn.Module,
        shape: tuple[int, int, int, int],
        device: torch.device | str | None = None,
        *,
        on_step: Callable[[int, torch.Tensor], None] | None = None,
        metadata: dict[str, torch.Tensor] | None = None,
        metadata_mask: dict[str, torch.Tensor] | None = None,
        generator: torch.Generator | None = None,
    ) -> torch.Tensor:
        """Generate samples and report the initial state and each completed step."""
        if len(shape) != 4 or any(type(size) is not int or size < 1 for size in shape):
            raise ValueError("shape must contain four positive dimensions [B, C, H, W].")
        parameter = next(model.parameters(), None)
        if device is None:
            if parameter is None:
                raise ValueError("model must have parameters or device must be provided.")
            device = parameter.device
        device = torch.device(device)
        model_dtype = parameter.dtype if parameter is not None else torch.float32
        schedule = self.sampling_sigmas(device, dtype=model_dtype)
        images = schedule[0] * torch.randn(
            shape, device=device, dtype=schedule.dtype, generator=generator
        )
        conditioning = self._sampling_conditioning(model, device, metadata, metadata_mask)

        def denoise(state: torch.Tensor, sigma: torch.Tensor) -> torch.Tensor:
            sigmas = sigma.expand(shape[0])
            model_inputs, noise_labels = self.precondition_inputs(state, sigmas)
            prediction = model(model_inputs.to(dtype=model_dtype), noise_labels, **conditioning)
            return self.estimate_clean_image(state, sigmas, prediction)

        was_training = model.training
        model.eval()
        try:
            if on_step is not None:
                on_step(0, images)
            for step in range(1, self.num_steps + 1):
                sigma, next_sigma = schedule[step - 1], schedule[step]
                denoised = denoise(images, sigma)
                if step == self.num_steps:
                    # The Euler update to zero equals the denoiser output.
                    images = denoised
                else:
                    delta = next_sigma - sigma
                    slope = (images - denoised) / sigma
                    proposal = images + delta * slope
                    next_slope = (proposal - denoise(proposal, next_sigma)) / next_sigma
                    images = images + delta * (slope + next_slope) / 2
                if on_step is not None:
                    on_step(step, images)
        finally:
            model.train(was_training)

        return images

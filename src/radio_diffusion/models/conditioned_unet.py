"""Condition a U-Net on scalar metadata and diffusion time."""

import torch
from torch import nn

from radio_diffusion.models.unet import UNet


class ConditionedUNet(nn.Module):
    """Append metadata values to the U-Net's timestep embedding.

    Fields are numerical scalars or booleans. With validity masks enabled,
    invalid values are zeroed and each mask is included alongside its value.
    An empty field selection runs the U-Net with timestep conditioning alone.
    """

    supports_conditioning = True

    def __init__(
        self,
        conditioning_params: list[str],
        use_validity_masks: bool = False,
        **unet_kwargs,
    ) -> None:
        super().__init__()
        if not isinstance(conditioning_params, list) or any(
            not isinstance(field, str) or not field.strip()
            for field in conditioning_params
        ):
            raise ValueError("conditioning_params must be a list of nonempty field names.")
        if len(conditioning_params) != len(set(conditioning_params)):
            raise ValueError("conditioning_params must contain unique field names.")
        if not isinstance(use_validity_masks, bool):
            raise ValueError("use_validity_masks must be true or false.")

        self.conditioning_params = tuple(conditioning_params)
        self.use_validity_masks = use_validity_masks
        metadata_dim = len(self.conditioning_params) * (2 if use_validity_masks else 1)
        self.unet = UNet(extra_conditioning_dim=metadata_dim, **unet_kwargs)

    def forward(
        self,
        noisy_images: torch.Tensor,
        timesteps: torch.Tensor,
        metadata: dict[str, torch.Tensor] | None = None,
        metadata_mask: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        if not self.conditioning_params:
            return self.unet(noisy_images, timesteps)
        if not isinstance(metadata, dict):
            raise ValueError("ConditionedUNet requires a dictionary of selected metadata.")
        masks = metadata_mask if self.use_validity_masks else None
        if self.use_validity_masks and not isinstance(masks, dict):
            raise ValueError("ConditionedUNet requires configured validity masks.")
        self.unet._validate_inputs(noisy_images, timesteps)

        batch_size = noisy_images.shape[0]
        scalar_shapes = ((batch_size,), (batch_size, 1))
        time_embedding = self.unet.time_embedding(timesteps)
        features = []
        for field in self.conditioning_params:
            value = metadata.get(field)
            if (
                not isinstance(value, torch.Tensor)
                or value.is_complex()
                or value.shape not in scalar_shapes
            ):
                raise ValueError(
                    f"Conditioning field {field!r} must be a numerical or boolean "
                    "tensor shaped [B] or [B, 1]."
                )
            value = value.reshape(batch_size).to(time_embedding)
            if masks is not None:
                valid = masks.get(field)
                if (
                    not isinstance(valid, torch.Tensor)
                    or valid.dtype != torch.bool
                    or valid.shape not in scalar_shapes
                ):
                    raise ValueError(
                        f"Validity mask {field!r} must be a boolean tensor "
                        "shaped [B] or [B, 1]."
                    )
                valid = valid.reshape(batch_size).to(device=time_embedding.device)
                features.extend((torch.where(valid, value, 0), valid.to(time_embedding)))
            else:
                features.append(value)

        embedding = torch.cat((time_embedding, torch.stack(features, dim=1)), dim=1)
        return self.unet._forward_with_embedding(noisy_images, embedding)

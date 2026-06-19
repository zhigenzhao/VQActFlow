"""RGB encoder with SpatialSoftmax for observation encoding."""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch import Tensor


class SpatialSoftmax(nn.Module):
    """Spatial Soft Argmax for converting 2D feature maps to keypoint coordinates.

    Args:
        input_shape: (C, H, W) input feature map shape.
        num_kp: Number of keypoints. If None, uses input channels.
    """

    def __init__(self, input_shape: tuple[int, int, int], num_kp: int | None = None):
        super().__init__()
        assert len(input_shape) == 3
        self._in_c, self._in_h, self._in_w = input_shape

        if num_kp is not None:
            self.nets = nn.Conv2d(self._in_c, num_kp, kernel_size=1)
            self._out_c = num_kp
        else:
            self.nets = None
            self._out_c = self._in_c

        pos_x, pos_y = np.meshgrid(
            np.linspace(-1.0, 1.0, self._in_w),
            np.linspace(-1.0, 1.0, self._in_h),
        )
        pos_x = torch.from_numpy(pos_x.reshape(self._in_h * self._in_w, 1)).float()
        pos_y = torch.from_numpy(pos_y.reshape(self._in_h * self._in_w, 1)).float()
        self.register_buffer("pos_grid", torch.cat([pos_x, pos_y], dim=1))

    def forward(self, features: Tensor) -> Tensor:
        """(B, C, H, W) -> (B, K, 2) spatial keypoint coordinates."""
        if self.nets is not None:
            features = self.nets(features)

        features = features.reshape(-1, self._in_h * self._in_w)
        attention = F.softmax(features, dim=-1)
        expected_xy = attention @ self.pos_grid
        return expected_xy.view(-1, self._out_c, 2)


def _get_output_shape(module: nn.Module, input_shape: tuple) -> tuple:
    """Compute output shape of a module given input shape."""
    with torch.no_grad():
        dummy = torch.zeros(*input_shape)
        output = module(dummy)
        return tuple(output.shape)


def _replace_batch_norm_with_group_norm(module: nn.Module) -> nn.Module:
    """Replace BatchNorm2d with GroupNorm in the module tree."""
    for name, child in module.named_children():
        if isinstance(child, nn.BatchNorm2d):
            num_groups = max(1, child.num_features // 16)
            setattr(module, name, nn.GroupNorm(num_groups=num_groups, num_channels=child.num_features))
        else:
            _replace_batch_norm_with_group_norm(child)
    return module


class RgbEncoder(nn.Module):
    """RGB encoder: ResNet backbone with SpatialSoftmax pooling and linear projection.

    ResNet + optional GroupNorm + SpatialSoftmax + Linear.
        Output: ``(B, C, H, W) -> (B, output_dim)``

    Args:
        image_shape: (C, H, W) input image shape.
        vision_backbone: torchvision ResNet name, e.g. "resnet18" (default).
        output_dim: Output feature dimensionality.
        crop_shape: (H, W) crop shape, or None for no cropping.
        crop_is_random: Use random crop during training (else center crop).
        pretrained_backbone_weights: Pretrained weights string or None.
        use_group_norm: Replace BatchNorm with GroupNorm.
        spatial_softmax_num_keypoints: Number of keypoints for SpatialSoftmax.
    """

    def __init__(
        self,
        image_shape: tuple[int, int, int],
        vision_backbone: str = "resnet18",
        output_dim: int = 512,
        crop_shape: tuple[int, int] | None = (84, 84),
        crop_is_random: bool = True,
        pretrained_backbone_weights: str | None = None,
        use_group_norm: bool = True,
        spatial_softmax_num_keypoints: int = 32,
    ):
        super().__init__()
        # Normalize HWC → CHW if the last dim looks like channels (≤4) and first dim doesn't.
        if len(image_shape) == 3 and image_shape[2] <= 4 and image_shape[0] > 4:
            image_shape = (image_shape[2], image_shape[0], image_shape[1])

        if crop_shape is not None:
            self.do_crop = True
            self.center_crop = torchvision.transforms.CenterCrop(crop_shape)
            if crop_is_random:
                self.maybe_random_crop = torchvision.transforms.RandomCrop(crop_shape)
            else:
                self.maybe_random_crop = self.center_crop
        else:
            self.do_crop = False

        self._init_resnet(image_shape, vision_backbone, output_dim, crop_shape,
                          pretrained_backbone_weights, use_group_norm,
                          spatial_softmax_num_keypoints)

    def _init_resnet(self, image_shape, vision_backbone, output_dim, crop_shape,
                     pretrained_backbone_weights, use_group_norm,
                     spatial_softmax_num_keypoints):
        """Initialize ResNet backbone with SpatialSoftmax pooling."""
        backbone_model = getattr(torchvision.models, vision_backbone)(weights=pretrained_backbone_weights)
        self.backbone = nn.Sequential(*(list(backbone_model.children())[:-2]))

        if use_group_norm:
            if pretrained_backbone_weights:
                raise ValueError("Cannot replace BatchNorm in pretrained model without ruining weights!")
            self.backbone = _replace_batch_norm_with_group_norm(self.backbone)

        dummy_shape_h_w = crop_shape if crop_shape is not None else image_shape[1:]
        dummy_shape = (1, image_shape[0], *dummy_shape_h_w)
        feature_map_shape = _get_output_shape(self.backbone, dummy_shape)[1:]

        self.pool = SpatialSoftmax(feature_map_shape, num_kp=spatial_softmax_num_keypoints)
        self.feature_dim = spatial_softmax_num_keypoints * 2

        self.out = nn.Linear(self.feature_dim, output_dim)
        self.relu = nn.ReLU()

    def forward(self, x: Tensor) -> Tensor:
        """Encode images: ``(B, C, H, W) -> (B, output_dim)``."""
        if self.do_crop:
            if self.training:
                x = self.maybe_random_crop(x)
            else:
                x = self.center_crop(x)

        x = torch.flatten(self.pool(self.backbone(x)), start_dim=1)
        x = self.relu(self.out(x))
        return x

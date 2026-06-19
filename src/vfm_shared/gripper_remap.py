"""Processor step to remap gripper actions from [0,1] to [-1,1] for LIBERO eval."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from lerobot.configs.types import PipelineFeatureType, PolicyFeature
from lerobot.processor.core import EnvAction, PolicyAction, RobotAction
from lerobot.processor.pipeline import ActionProcessorStep


@dataclass
class GripperRemapProcessorStep(ActionProcessorStep):
    """Remaps gripper dimension from [0, 1] to [-1, 1].

    Handles the mismatch between datasets storing gripper in [0, 1]
    and simulators like LIBERO expecting [-1, 1].
    """

    gripper_dim: int = 6

    def action(self, action: PolicyAction | RobotAction | EnvAction) -> PolicyAction | RobotAction | EnvAction:
        assert isinstance(action, torch.Tensor)
        action = action.clone()
        action[..., self.gripper_dim] = action[..., self.gripper_dim] * 2.0 - 1.0
        return action

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        return features

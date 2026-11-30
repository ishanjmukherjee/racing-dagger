"""The learner: an MLP from the observation to one steering command.

``depth`` hidden layers of ``width`` units feed a linear output. With
``depth = 0`` the policy is linear in the observation, the setting where the
learner may be unable to represent the expert at all.

The output is not squashed. The expert's labels lie in [-1, 1] and the car
clips whatever it is given to that range, so a linear head regresses on the
labels directly and avoids the vanishing gradients a tanh would have at the
labels of exactly +-1 that the expert gives when it steers at full lock.
``rollout`` clips the learner's output before scoring and executing it.

An ``MLPPolicy`` is a ``rollout.Policy``: called on observations ``(B,
obs_dim)`` it returns commands ``(B,)``. It casts observations to its own
device and dtype, and returns commands on the observations' device.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

ACTIVATIONS = {"relu": nn.ReLU, "tanh": nn.Tanh, "gelu": nn.GELU}


@dataclass(frozen=True)
class PolicyConfig:
    width: int = 64
    depth: int = 2
    activation: str = "relu"

    def __post_init__(self) -> None:
        if self.width < 1 or self.depth < 0:
            raise ValueError("width must be positive and depth non-negative")
        if self.activation not in ACTIVATIONS:
            raise ValueError(f"activation must be one of {sorted(ACTIVATIONS)}")

    def n_params(self, obs_dim: int) -> int:
        """Parameter count for observations of size ``obs_dim``."""
        if self.depth == 0:
            return obs_dim + 1
        w = self.width
        return (obs_dim + 1) * w + (self.depth - 1) * (w + 1) * w + w + 1


class MLPPolicy(nn.Module):
    def __init__(self, obs_dim: int, config: PolicyConfig = PolicyConfig()):
        super().__init__()
        self.obs_dim = obs_dim
        self.config = config
        layers: list[nn.Module] = []
        size = obs_dim
        for _ in range(config.depth):
            layers += [nn.Linear(size, config.width), ACTIVATIONS[config.activation]()]
            size = config.width
        layers.append(nn.Linear(size, 1))
        self.net = nn.Sequential(*layers)

    @property
    def n_params(self) -> int:
        return sum(p.numel() for p in self.parameters())

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Unclipped steering commands ``(B,)``, on the device of ``obs``."""
        first = self.net[0].weight
        out = self.net(obs.to(first.device, first.dtype)).squeeze(-1)
        return out.to(obs.device)

    def save(self, path: Path | str) -> None:
        torch.save(
            {"obs_dim": self.obs_dim, "config": dataclasses.asdict(self.config), "state_dict": self.state_dict()},
            path,
        )

    @classmethod
    def load(cls, path: Path | str, device: torch.device | str | None = None) -> MLPPolicy:
        saved = torch.load(path, map_location=device or "cpu", weights_only=True)
        policy = cls(saved["obs_dim"], PolicyConfig(**saved["config"]))
        policy.load_state_dict(saved["state_dict"])
        return policy.to(device).eval()

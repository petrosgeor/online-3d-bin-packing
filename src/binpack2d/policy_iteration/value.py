"""A value network that scores afterstates."""

import torch
from jaxtyping import Float32, Int64, UInt8
from torch import Tensor, nn


class ValueNetwork(nn.Module):
    """Scores afterstates for one fixed lookahead k, on any grid size.

    The grid branch is convolutional and pooled over all positions, so its
    weights do not depend on H or W. The items branch reads the k item sizes as
    one flat vector, which ties the network to its lookahead.

    Args:
        lookahead: number of item slots k in the input, k >= 1.
    """

    def __init__(self, lookahead: int) -> None:
        super().__init__()
        if lookahead < 1:
            raise ValueError(f"lookahead must be at least 1, got {lookahead}")
        self.lookahead = lookahead
        channels, item_features, hidden = 32, 32, 64

        # Input: the grid with a ring of 1s, as one channel, (N, 1, H + 2, W + 2).
        # padding=1 keeps that size through every layer.
        self.grid_branch = nn.Sequential(
            nn.Conv2d(1, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        # Input: item sizes as fractions of the bin, (N, k, 2).
        self.items_branch = nn.Sequential(
            nn.Flatten(),
            nn.Linear(2 * lookahead, item_features),
            nn.ReLU(),
        )
        # Input: the grid branch's mean and max per channel, then the item
        # features, (N, 2 * channels + item_features).
        self.head = nn.Sequential(
            nn.Linear(2 * channels + item_features, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 1),
        )

    def forward(
        self,
        grid: UInt8[Tensor, "N H W"],
        items: Int64[Tensor, "N k 2"],
    ) -> Float32[Tensor, " N"]:
        """Return the predicted remaining fill of each afterstate.

        ``grid`` holds 1 for occupied cells and 0 for free ones. ``items``
        holds ``(height, width)`` per slot, with ``(0, 0)`` for an empty slot.
        """
        H, W = grid.shape[1:]

        # Wall ring: the cells outside the bin count as occupied, so an
        # item against a wall looks the same as one against another item.
        walled = nn.functional.pad(
            grid.float().unsqueeze(1), (1, 1, 1, 1), value=1.0
        )  # (N, 1, H + 2, W + 2)

        # Grid branch, pooled over all positions so the weights do not
        # depend on H or W: mean and max per channel.
        features = self.grid_branch(walled)  # (N, channels, H + 2, W + 2)
        grid_features = torch.cat(
            [features.mean(dim=(2, 3)), features.amax(dim=(2, 3))], dim=1
        )  # (N, 2 * channels)

        # Items branch: sizes as fractions of the bin; (0, 0) stays 0.
        bin_size = torch.tensor([H, W], dtype=torch.float32, device=items.device)
        item_features = self.items_branch(items.float() / bin_size)  # (N, 32)

        # Head. squeeze(-1), not squeeze(): with N = 1 the latter would
        # drop the batch dimension too.
        joined = torch.cat([grid_features, item_features], dim=1)
        return self.head(joined).squeeze(-1)

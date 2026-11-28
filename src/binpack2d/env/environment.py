"""A batched 2D online bin packing environment."""

from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Bool, Float32, Int, Int64, UInt8
from torch import Tensor

from binpack2d.env.generators import ItemGenerator, UniformGenerator
from binpack2d.env.placement import append_item, place_items, valid_placements


@dataclass(frozen=True)
class Observation:
    """What the agent sees for every bin."""

    grid: UInt8[Tensor, "B H W"]
    """1 where a cell is occupied, 0 where it is free. Row 0 is the top row."""
    items: Int64[Tensor, "B k 2"]
    """The k visible items as ``(height, width)``; ``(0, 0)`` means no item."""
    mask: Bool[Tensor, "B m H W"]
    """``mask[b, i, r, c]``: visible item i of bin b fits with its top-left at (r, c)."""

    def subset(self, bins_indices: Int64[Tensor, " n"]) -> "Observation":
        """Return the observation of the listed bins only, in the listed order."""
        return Observation(
            grid=self.grid[bins_indices],
            items=self.items[bins_indices],
            mask=self.mask[bins_indices],
        )


def sequence_rng(
    seed: int, bin_index: int, episode: int, shared: bool
) -> torch.Generator:
    """The CPU random generator for one bin's item sequence in one episode.

    The seed comes from NumPy's ``SeedSequence`` with spawn key
    ``(bin_index, episode)``, or ``(episode,)`` with ``shared=True`` so every
    bin's j-th episode gets the same sequence.
    """
    spawn_key = (episode,) if shared else (bin_index, episode)
    state = np.random.SeedSequence(seed, spawn_key=spawn_key).generate_state(
        1, dtype=np.uint64
    )
    return torch.Generator().manual_seed(int(state[0]))


class BinPackingEnv:
    """B bins of size H x W, stepped together with explicit per-bin control.

    Args:
        batch_size: number of bins B.
        height, width: grid size H x W.
        lookahead: number of items each bin sees, k >= 1 (k = 1 is pure
            online packing).
        selection_window: the agent may place any of the first m visible
            items, 1 <= m <= k.
        generator: item generator; defaults to ``UniformGenerator()``.
        shared_items: if true, every bin's j-th episode gets the same items.
        seed: base seed. Bin b's j-th item sequence depends only on
            ``(seed, b, j)``: not on k, m, the policy, or when bins reset.
        device: torch device for all state.
    """

    def __init__(
        self,
        batch_size: int,
        height: int,
        width: int,
        lookahead: int,
        selection_window: int = 1,
        generator: ItemGenerator | None = None,
        shared_items: bool = False,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        for name, value in (
            ("batch_size", batch_size),
            ("height", height),
            ("width", width),
            ("lookahead", lookahead),
        ):
            if value < 1:
                raise ValueError(f"{name} must be at least 1, got {value}")
        if not 1 <= selection_window <= lookahead:
            raise ValueError(
                f"selection_window must be in 1..lookahead ({lookahead}), "
                f"got {selection_window}"
            )
        if seed < 0:
            raise ValueError(f"seed must be non-negative, got {seed}")
        self.batch_size = batch_size
        self.height = height
        self.width = width
        self.lookahead = lookahead
        self.selection_window = selection_window
        self.generator = generator if generator is not None else UniformGenerator()
        self.shared_items = shared_items
        self.seed = seed
        self.device = torch.device(device)

        self.max_items = self.generator.max_items(height, width)
        if self.max_items < 1:
            raise ValueError(
                f"generator yields no items for a {height}x{width} bin "
                f"(max_items {self.max_items})"
            )

        B, H, W, k, max_items = batch_size, height, width, lookahead, self.max_items
        dev = self.device
        self._grid = torch.zeros(B, H, W, dtype=torch.uint8, device=dev)
        self._sequences = torch.zeros(B, max_items, 2, dtype=torch.int64, device=dev)
        # Index into _sequences of each bin's next unread item; may pass max_items.
        self._pointer = torch.zeros(B, dtype=torch.int64, device=dev)
        self._window = torch.zeros(B, k, 2, dtype=torch.int64, device=dev)
        self._mask = torch.zeros(
            B, selection_window, H, W, dtype=torch.bool, device=dev
        )
        self._done = torch.ones(B, dtype=torch.bool, device=dev)
        # Episode counters are only used to derive seeds, so they live on CPU.
        self._episode = torch.zeros(B, dtype=torch.int64)
        self._next_episode = torch.zeros(B, dtype=torch.int64)
        self._started = False

    # --- reset ---------------------------------------------------------------

    def reset(self, mask: Bool[Tensor, " B"] | None = None) -> Observation:
        """Restart the bins where ``mask`` is true (all bins if ``mask`` is None).

        A restarted bin gets an empty grid and the item sequence of its next
        episode. Other bins are left as they were.
        """
        if mask is None:
            mask = torch.ones(self.batch_size, dtype=torch.bool)
        elif mask.dtype != torch.bool or mask.shape != (self.batch_size,):
            raise TypeError(
                f"mask must be a bool tensor of shape ({self.batch_size},), "
                f"got {mask.dtype} of shape {tuple(mask.shape)}"
            )
        bins = mask.nonzero().flatten().tolist()

        grid = self._grid.clone()
        sequences = self._sequences.clone()
        window = self._window.clone()
        pointer = self._pointer.clone()
        # Each restarted bin draws n items for its new episode (n <= max_items;
        # a generator may return fewer). They are stored twice, padded with
        # (0, 0) = "no item" where needed:
        #   sequences: (B, max_items, 2)  the whole episode, a common length
        #   window:    (B, k, 2)          the first k items, what the bin sees
        k, max_items = self.lookahead, self.max_items
        for b in bins:
            episode = int(self._next_episode[b])
            items: Int64[Tensor, "n 2"] = self._draw_sequence(b, episode)
            sequences[b] = _pad_items(items, max_items).to(self.device)
            window[b] = _pad_items(items, k).to(self.device)
            pointer[b] = k  # the first k items are already in the window
            grid[b] = 0
            self._episode[b] = episode
            self._next_episode[b] = episode + 1

        self._grid, self._sequences = grid, sequences
        self._window, self._pointer = window, pointer
        self._refresh_mask_and_done()
        self._started = True
        return self.observation

    # --- step ----------------------------------------------------------------

    def step(
        self,
        actions: Int[Tensor, "n 3"],
        bins_indices: Int[Tensor, " n"] | None = None,
    ) -> tuple[Observation, Float32[Tensor, " B"], Bool[Tensor, " B"]]:
        """Place one item in each of the listed bins.

        Row ``i`` of ``actions`` is ``(item_index, row, col)`` for bin
        ``bins_indices[i]``; with ``bins_indices=None`` every bin is stepped. Listed
        bins must not be done (``RuntimeError``). Every action is checked against
        the mask before anything changes (``ValueError``). Nothing resets
        automatically.

        Returns:
            The observation, reward and done flags for all B bins. ``reward[b]`` is
            the placed area over H * W, and 0 for bins that were not stepped.
        """
        self._require_started()
        B, H, W = self.batch_size, self.height, self.width
        m, max_items = self.selection_window, self.max_items

        # The bins to step: all of them, or the checked list.
        if bins_indices is None:
            bins_indices = torch.arange(B, device=self.device)
        else:
            bins_indices = self._checked_bins_indices(bins_indices)
        n = len(bins_indices)
        listed_done = self._done[bins_indices]
        if listed_done.any():
            bins = bins_indices[listed_done].tolist()
            raise RuntimeError(f"bins {bins} are done; call reset(done) before step")

        # Validate every action before changing any state: first that the
        # indices are in range, then that the bin's mask allows the placement.
        if not _is_integer(actions.dtype) or actions.shape != (n, 3):
            raise TypeError(
                f"actions must be an integer tensor of shape ({n}, 3), "
                f"got {actions.dtype} of shape {tuple(actions.shape)}"
            )
        actions = actions.to(self.device, torch.int64)
        item_index, row, col = actions.unbind(dim=1)
        in_range = (
            (item_index >= 0)
            & (item_index < m)
            & (row >= 0)
            & (row < H)
            & (col >= 0)
            & (col < W)
        )
        if not in_range.all():
            bins = bins_indices[~in_range].tolist()
            raise ValueError(f"action out of range for bins {bins}")
        allowed = self._mask[bins_indices, item_index, row, col]
        if not allowed.all():
            bins = bins_indices[~allowed].tolist()
            raise ValueError(
                f"invalid placement for bins {bins} (not allowed by the mask)"
            )

        # Place each listed bin's item. This is the deterministic part of
        # the step: the new grid, the k - 1 items still visible, the reward.
        stepped_grid, kept, stepped_reward = place_items(
            self._grid[bins_indices],
            self._window[bins_indices],
            item_index,
            row,
            col,
        )

        # The arriving item: the next unread item of each listed bin's
        # sequence, or (0, 0) once the sequence has run out.
        stepped_pointer = self._pointer[bins_indices]
        has_next = (stepped_pointer < max_items).view(n, 1)
        arriving = self._sequences[
            bins_indices, stepped_pointer.clamp(max=max_items - 1)
        ]
        arriving = torch.where(has_next, arriving, torch.zeros_like(arriving))

        # Put the arriving item in the window's last slot.
        stepped_window = append_item(kept, arriving)

        # Commit: copy the state, overwrite the listed bins' rows, and
        # recompute masks and done flags. The reward gets one entry per bin,
        # zero for the bins that were not stepped.
        grid, window, pointer = (
            self._grid.clone(),
            self._window.clone(),
            self._pointer.clone(),
        )
        grid[bins_indices] = stepped_grid
        window[bins_indices] = stepped_window
        pointer[bins_indices] = stepped_pointer + 1
        reward = torch.zeros(B, dtype=torch.float32, device=self.device)
        reward[bins_indices] = stepped_reward
        self._grid, self._window, self._pointer = grid, window, pointer
        self._refresh_mask_and_done()
        return self.observation, reward, self._done

    # --- read-only state -----------------------------------------------------

    @property
    def observation(self) -> Observation:
        """The current observation for all bins."""
        self._require_started()
        return Observation(
            grid=self._grid,
            items=self._window,
            mask=self._mask,
        )

    @property
    def done(self) -> Bool[Tensor, " B"]:
        """True for bins where none of the first m items fits anywhere."""
        self._require_started()
        return self._done

    @property
    def fill_ratio(self) -> Float32[Tensor, " B"]:
        """Occupied cells divided by H * W, per bin."""
        self._require_started()
        occupied = self._grid.sum(dim=(1, 2)).to(torch.float32)
        return occupied / (self.height * self.width)

    @property
    def sequences(self) -> Int64[Tensor, "B max_items 2"]:
        """Each bin's full item sequence for its current episode, zero-padded."""
        self._require_started()
        return self._sequences

    @property
    def episode_index(self) -> Int64[Tensor, " B"]:
        """Index j of each bin's current episode (0 after the first reset)."""
        self._require_started()
        return self._episode.clone()

    # --- internals -----------------------------------------------------------

    def _require_started(self) -> None:
        if not self._started:
            raise RuntimeError("call reset() before using the environment")

    def _checked_bins_indices(
        self, bins_indices: Int[Tensor, " n"]
    ) -> Int64[Tensor, " n"]:
        """Check a list of bins to step and return it as int64 on the device."""
        B = self.batch_size
        if not _is_integer(bins_indices.dtype) or bins_indices.ndim != 1:
            raise TypeError(
                "bins_indices must be a one-dimensional integer tensor, "
                f"got {bins_indices.dtype} of shape {tuple(bins_indices.shape)}"
            )
        bins_indices = bins_indices.to(self.device, torch.int64)
        if len(bins_indices) == 0:
            raise ValueError("bins_indices is empty: list at least one bin")
        out_of_range = (bins_indices < 0) | (bins_indices >= B)
        if out_of_range.any():
            bad = bins_indices[out_of_range].tolist()
            raise ValueError(f"bins_indices {bad} are not in 0..{B - 1}")
        if len(bins_indices.unique()) != len(bins_indices):
            raise ValueError(f"bins_indices lists a bin twice: {bins_indices.tolist()}")
        return bins_indices

    def _draw_sequence(self, bin_index: int, episode: int) -> Int64[Tensor, "n 2"]:
        """Draw and check one bin's item sequence for one episode (on CPU)."""
        rng = sequence_rng(self.seed, bin_index, episode, self.shared_items)
        items = self.generator.sample(self.height, self.width, rng)
        name = type(self.generator).__name__
        if items.dtype != torch.int64 or items.ndim != 2 or items.shape[1] != 2:
            raise ValueError(
                f"{name} must return an int64 tensor of shape (n, 2), "
                f"got {items.dtype} of shape {tuple(items.shape)}"
            )
        if not 1 <= len(items) <= self.max_items:
            raise ValueError(
                f"{name} returned {len(items)} items; expected 1..{self.max_items}"
            )
        heights, widths = items[:, 0], items[:, 1]
        bad = (
            (heights < 1)
            | (heights > self.height)
            | (widths < 1)
            | (widths > self.width)
        )
        if bad.any():
            item = tuple(items[bad.nonzero()[0, 0]].tolist())
            raise ValueError(
                f"{name} produced item {item}, which does not fit a "
                f"{self.height}x{self.width} bin"
            )
        return items.cpu()

    def _refresh_mask_and_done(self) -> None:
        self._mask = valid_placements(
            self._grid, self._window[:, : self.selection_window]
        )
        self._done = ~self._mask.flatten(start_dim=1).any(dim=1)


def _pad_items(items: Int64[Tensor, "n 2"], length: int) -> Int64[Tensor, "length 2"]:
    """The first ``length`` items, padded with ``(0, 0)`` ("no item") if fewer."""
    padded = torch.zeros(length, 2, dtype=items.dtype, device=items.device)
    count = min(len(items), length)
    padded[:count] = items[:count]
    return padded


def _is_integer(dtype: torch.dtype) -> bool:
    """True for torch integer dtypes (bool is not an integer here)."""
    return not (dtype.is_floating_point or dtype.is_complex or dtype == torch.bool)

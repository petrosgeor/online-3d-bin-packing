"""A batched 3D online bin packing environment."""

from dataclasses import dataclass

import numpy as np
import torch
from jaxtyping import Bool, Float32, Int, Int64
from torch import Tensor

from binpack3d.env.candidates import landed_candidates, snap_to_lattice
from binpack3d.env.generators import ItemGenerator
from binpack3d.env.indexing import candidate_count, candidate_parts_from_index
from binpack3d.env.placement import append_item, place_boxes

MAX_LATTICE_POINTS_PER_SIDE = 2**18
"""A bin side may span at most this many lattice pitches, so that float32
arithmetic on coordinates stays far below half a pitch."""


@dataclass(frozen=True)
class Observation:
    """What the agent sees for every bin."""

    boxes: Float32[Tensor, "B max_items 6"]
    """The placed boxes in placement order, each as its low and high corner
    ``(x_lo, y_lo, z_lo, x_hi, y_hi, z_hi)`` in metres. Empty rows are zero."""
    count: Int64[Tensor, " B"]
    """The number of placed boxes."""
    items: Float32[Tensor, "B k 3"]
    """The k visible items as ``(dx, dy, dz)``; a zero row means no item."""
    candidates: Float32[Tensor, "B C 6"]
    """``candidates[b, c]``: the box that candidate ``c`` would add to bin ``b``,
    already landed; all zeros when the candidate is not valid. The index ``c``
    is explained in ``binpack3d.env.indexing``."""
    valid: Bool[Tensor, "B C"]
    """``valid[b, c]``: candidate ``c`` is a legal placement in bin ``b``."""

    def subset(self, bins_indices: Int64[Tensor, " n"]) -> "Observation":
        """Return the observation of the listed bins only, in the listed order."""
        return Observation(
            boxes=self.boxes[bins_indices],
            count=self.count[bins_indices],
            items=self.items[bins_indices],
            candidates=self.candidates[bins_indices],
            valid=self.valid[bins_indices],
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
    """B bins of size X x Y x Z metres, stepped together with explicit per-bin control.

    The geometry is exact: there is no physics and no stability rule. A box
    rests on the highest box under its footprint, or on the floor, and may
    overhang. Items are not rotated.

    Args:
        batch_size: number of bins B.
        bin_size: the bin sides ``(X, Y, Z)`` in metres.
        max_items: capacity of each bin's box list. A bin that holds this many
            boxes is done.
        lookahead: number of items each bin sees, k >= 1 (k = 1 is pure
            online packing).
        generator: item generator.
        selection_window: the agent may place any of the first m visible
            items, 1 <= m <= k.
        tolerance: pitch of the coordinate lattice in metres. All sizes and
            coordinates are snapped to it, and two coordinates are compared
            with a margin of half a pitch.
        shared_items: if true, every bin's j-th episode gets the same items.
        seed: base seed. Bin b's j-th item sequence depends only on
            ``(seed, b, j)``: not on k, m, the policy, or when bins reset.
        device: torch device for all state.
    """

    def __init__(
        self,
        batch_size: int,
        bin_size: tuple[float, float, float],
        max_items: int,
        lookahead: int,
        generator: ItemGenerator,
        selection_window: int = 1,
        tolerance: float = 1e-4,
        shared_items: bool = False,
        seed: int = 0,
        device: str | torch.device = "cpu",
    ) -> None:
        for name, value in (
            ("batch_size", batch_size),
            ("max_items", max_items),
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
        if tolerance <= 0:
            raise ValueError(f"tolerance must be positive, got {tolerance}")
        if len(bin_size) != 3:
            raise ValueError(f"bin_size must have three sides, got {bin_size}")
        largest_side = MAX_LATTICE_POINTS_PER_SIDE * tolerance
        for side in bin_size:
            if side <= 0:
                raise ValueError(f"every bin side must be positive, got {bin_size}")
            if side > largest_side:
                raise ValueError(
                    f"bin side {side} is too large for tolerance {tolerance}: "
                    f"the largest side is {largest_side} m"
                )
        self.batch_size = batch_size
        self.max_items = max_items
        self.lookahead = lookahead
        self.selection_window = selection_window
        self.generator = generator
        self.tolerance = tolerance
        self.shared_items = shared_items
        self.seed = seed
        self.device = torch.device(device)
        self.num_candidates = candidate_count(selection_window, max_items)

        dev = self.device
        self.bin_size: Float32[Tensor, " 3"] = snap_to_lattice(
            torch.tensor(bin_size, dtype=torch.float32, device=dev), tolerance
        )
        if (self.bin_size < tolerance / 2).any():
            raise ValueError(
                f"a bin side of {bin_size} is smaller than tolerance {tolerance}"
            )

        B, k, C = batch_size, lookahead, self.num_candidates
        self._boxes = torch.zeros(B, max_items, 6, dtype=torch.float32, device=dev)
        self._count = torch.zeros(B, dtype=torch.int64, device=dev)
        self._sequences = torch.zeros(B, max_items, 3, dtype=torch.float32, device=dev)
        # Index into _sequences of each bin's next unread item; may pass max_items.
        self._pointer = torch.zeros(B, dtype=torch.int64, device=dev)
        self._window = torch.zeros(B, k, 3, dtype=torch.float32, device=dev)
        self._candidates = torch.zeros(B, C, 6, dtype=torch.float32, device=dev)
        self._valid = torch.zeros(B, C, dtype=torch.bool, device=dev)
        self._done = torch.ones(B, dtype=torch.bool, device=dev)
        # Episode counters are only used to derive seeds, so they live on CPU.
        self._episode = torch.zeros(B, dtype=torch.int64)
        self._next_episode = torch.zeros(B, dtype=torch.int64)
        self._started = False

    # --- reset ---------------------------------------------------------------

    def reset(self, mask: Bool[Tensor, " B"] | None = None) -> Observation:
        """Restart the bins where ``mask`` is true (all bins if ``mask`` is None).

        A restarted bin gets an empty box list and the item sequence of its next
        episode. Other bins keep their state and their existing candidate table.
        """
        if mask is None:
            mask = torch.ones(self.batch_size, dtype=torch.bool)
        elif mask.dtype != torch.bool or mask.shape != (self.batch_size,):
            raise TypeError(
                f"mask must be a bool tensor of shape ({self.batch_size},), "
                f"got {mask.dtype} of shape {tuple(mask.shape)}"
            )
        indices = mask.nonzero().flatten()
        if self._started and len(indices) == 0:
            return self.observation

        boxes, count = self._boxes.clone(), self._count.clone()
        sequences = self._sequences.clone()
        window = self._window.clone()
        pointer = self._pointer.clone()
        # Each restarted bin draws max_items items for its new episode. They
        # are stored twice:
        #   sequences: (B, max_items, 3)  the whole episode
        #   window:    (B, k, 3)          the first k items, what the bin sees,
        #                                 padded with zero rows if k > max_items
        k = self.lookahead
        for b in indices.tolist():
            episode = int(self._next_episode[b])
            items: Float32[Tensor, "max_items 3"] = self._draw_sequence(b, episode)
            sequences[b] = items.to(self.device)
            window[b] = _pad_items(items, k).to(self.device)
            pointer[b] = k  # the first k items are already in the window
            boxes[b] = 0
            count[b] = 0
            self._episode[b] = episode
            self._next_episode[b] = episode + 1

        self._boxes, self._count = boxes, count
        self._sequences = sequences
        self._window, self._pointer = window, pointer
        if not self._started or len(indices) == self.batch_size:
            self._compute_legal_actions()
        else:
            self._compute_legal_actions(indices.to(self.device))
        self._started = True
        return self.observation

    # --- step ----------------------------------------------------------------

    def step(
        self,
        actions: Int[Tensor, " n"],
        bins_indices: Int[Tensor, " n"] | None = None,
    ) -> tuple[Observation, Float32[Tensor, " B"], Bool[Tensor, " B"]]:
        """Place one item in each of the listed bins.

        ``actions[i]`` is a candidate index for bin ``bins_indices[i]``; with
        ``bins_indices=None`` every bin is stepped. Listed bins must not be done
        (``RuntimeError``). Every action is checked against the validity mask
        before anything changes (``ValueError``). Nothing resets automatically.

        For one bin with state ``s`` (its boxes and visible items), a step is:

        1. The action ``a = (item, box)``: the candidate index names one row of
           the legal actions of ``s``, which hold the landed box already.
        2. ``(x, reward) = place(s, a)``: the afterstate ``x`` has the new box
           and the k - 1 items that stay visible.
        3. ``w``: the next item of the bin's sequence.
        4. ``s' = arrive(x, w)``: the new item takes the last visible slot.
        5. The legal actions of ``s'``, which also say whether the bin is done.

        Returns:
            The observation, reward and done flags for all B bins. ``reward[b]``
            is the placed volume over X * Y * Z, and 0 for bins that were not
            stepped.
        """
        self._require_started()
        bins_indices, actions = self._checked_request(actions, bins_indices)
        m, max_items = self.selection_window, self.max_items

        # 1. The action a = (item, box) of each listed bin. The box is a row of
        # the candidates that _compute_legal_actions stored for this state, at
        # the end of the last step or reset: it is landed already, and it is
        # the box that the observation showed for this index.
        item_index, _, _, _ = candidate_parts_from_index(actions, m, max_items)
        landed: Float32[Tensor, "n 6"] = self._candidates[bins_indices, actions]

        # 2. (x, reward) = place(s, a): the new box list, the k - 1 items still
        # visible, the reward. Deterministic.
        stepped_boxes, stepped_count, kept, stepped_reward = place_boxes(
            self._boxes[bins_indices],
            self._count[bins_indices],
            self._window[bins_indices],
            item_index,
            landed,
            self.bin_size,
        )

        # 3. w: the next unread item of each listed bin's sequence.
        arriving, stepped_pointer = self._next_items(bins_indices)

        # 4. s' = arrive(x, w): the arriving item takes the window's last slot.
        stepped_window: Float32[Tensor, "n k 3"] = append_item(kept, arriving)

        # Commit s' for the listed bins; the other bins keep their state. The
        # reward gets one entry per bin, zero for the bins that were not stepped.
        boxes, count = self._boxes.clone(), self._count.clone()
        window, pointer = self._window.clone(), self._pointer.clone()
        boxes[bins_indices] = stepped_boxes
        count[bins_indices] = stepped_count
        window[bins_indices] = stepped_window
        pointer[bins_indices] = stepped_pointer
        reward: Float32[Tensor, " B"] = torch.zeros(
            self.batch_size, dtype=torch.float32, device=self.device
        )
        reward[bins_indices] = stepped_reward
        self._boxes, self._count = boxes, count
        self._window, self._pointer = window, pointer

        # 5. The legal actions of s', and the done flags.
        self._compute_legal_actions()
        return self.observation, reward, self._done

    # --- read-only state -----------------------------------------------------

    @property
    def observation(self) -> Observation:
        """The current observation for all bins."""
        self._require_started()
        return Observation(
            boxes=self._boxes,
            count=self._count,
            items=self._window,
            candidates=self._candidates,
            valid=self._valid,
        )

    @property
    def done(self) -> Bool[Tensor, " B"]:
        """True for bins with no valid candidate.

        Either none of the first m items has a legal placement, or the box list
        is full; in the second case ``count`` equals ``max_items``.
        """
        self._require_started()
        return self._done

    @property
    def fill_ratio(self) -> Float32[Tensor, " B"]:
        """Volume of the placed boxes divided by the bin volume, per bin."""
        self._require_started()
        sides = self._boxes[:, :, 3:] - self._boxes[:, :, :3]  # (B, max_items, 3)
        volume = sides.prod(dim=2).sum(dim=1)  # empty rows have volume 0
        return volume / self.bin_size.prod()

    @property
    def sequences(self) -> Float32[Tensor, "B max_items 3"]:
        """Each bin's full item sequence for its current episode."""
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

    def _checked_request(
        self,
        actions: Int[Tensor, " n"],
        bins_indices: Int[Tensor, " n"] | None,
    ) -> tuple[Int64[Tensor, " n"], Int64[Tensor, " n"]]:
        """Check a step request and return ``(bins_indices, actions)`` on the device.

        Nothing changes when a check fails. The checks, in order: the listed
        bins are well formed and not done, the actions are integers of the
        right shape and in range, and each bin's mask allows its action.
        """
        B, C = self.batch_size, self.num_candidates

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

        # First that the index is in range, then that the bin's mask allows it.
        if not _is_integer(actions.dtype) or actions.shape != (n,):
            raise TypeError(
                f"actions must be an integer tensor of shape ({n},), "
                f"got {actions.dtype} of shape {tuple(actions.shape)}"
            )
        actions = actions.to(self.device, torch.int64)
        in_range = (actions >= 0) & (actions < C)
        if not in_range.all():
            bins = bins_indices[~in_range].tolist()
            raise ValueError(f"action out of range for bins {bins}: not in 0..{C - 1}")
        # An invalid index raises: the policy must choose among the valid
        # candidates, which every observation marks before the policy acts.
        # A penalty mode is a possible alternative: accept any index and give
        # a negative reward for an invalid one. It is not implemented. Its open
        # point is what happens to the bin after an invalid choice: the state
        # stays unchanged, or the episode ends.
        allowed = self._valid[bins_indices, actions]
        if not allowed.all():
            bins = bins_indices[~allowed].tolist()
            raise ValueError(
                f"candidate is not valid for bins {bins} (see Observation.valid)"
            )
        return bins_indices, actions

    def _next_items(
        self, bins_indices: Int64[Tensor, " n"]
    ) -> tuple[Float32[Tensor, "n 3"], Int64[Tensor, " n"]]:
        """The item that arrives in each listed bin, and the bin's advanced pointer.

        The item is the next unread one of the bin's sequence, or a zero row
        ("no item") once the sequence has run out. Nothing is stored here.
        """
        n, max_items = len(bins_indices), self.max_items
        pointer = self._pointer[bins_indices]
        has_next = (pointer < max_items).view(n, 1)
        arriving = self._sequences[bins_indices, pointer.clamp(max=max_items - 1)]
        arriving = torch.where(has_next, arriving, torch.zeros_like(arriving))
        return arriving, pointer + 1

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

    def _draw_sequence(
        self, bin_index: int, episode: int
    ) -> Float32[Tensor, "max_items 3"]:
        """Draw, check and snap one bin's item sequence for one episode (on CPU)."""
        rng = sequence_rng(self.seed, bin_index, episode, self.shared_items)
        items = self.generator.sample(self.max_items, rng)
        name = type(self.generator).__name__
        if (
            not isinstance(items, Tensor)
            or items.dtype != torch.float32
            or items.shape != (self.max_items, 3)
        ):
            found = (
                f"{items.dtype} of shape {tuple(items.shape)}"
                if isinstance(items, Tensor)
                else type(items).__name__
            )
            raise ValueError(
                f"{name} must return a float32 tensor of shape "
                f"({self.max_items}, 3), got {found}"
            )
        items = items.cpu()
        if not torch.isfinite(items).all():
            raise ValueError(f"{name} produced an item with a side that is not finite")

        half = self.tolerance / 2
        snapped = snap_to_lattice(items, self.tolerance)
        vanishes = (snapped < half).any(dim=1)
        if vanishes.any():
            item = tuple(items[vanishes.nonzero()[0, 0]].tolist())
            raise ValueError(
                f"{name} produced item {item} with a side below the "
                f"tolerance {self.tolerance}"
            )
        too_large = (snapped - self.bin_size.cpu() > half).any(dim=1)
        if too_large.any():
            item = tuple(snapped[too_large.nonzero()[0, 0]].tolist())
            raise ValueError(
                f"{name} produced item {item}, which does not fit a bin of "
                f"{tuple(self.bin_size.tolist())}"
            )
        return snapped

    def _compute_legal_actions(
        self, bins_indices: Int64[Tensor, " n"] | None = None
    ) -> None:
        """Refresh legal actions and done flags for the listed bins, or all bins.

        ``landed_candidates`` builds them in four stages: corner points,
        footprints, landing, legality. The result is part of the observation,
        so the policy sees the landed box of every legal action before it
        chooses, and the next ``step`` reads the chosen box from it.

        A bin is done when it has no legal action.
        """
        boxes, count = self._boxes, self._count
        items = self._window[:, : self.selection_window]
        if bins_indices is not None:
            if len(bins_indices) == 0:
                return
            boxes = boxes[bins_indices]
            count = count[bins_indices]
            items = items[bins_indices]

        candidates, valid = landed_candidates(
            boxes, count, items, self.bin_size, self.tolerance
        )
        done = ~valid.any(dim=1)
        if bins_indices is None:
            self._candidates, self._valid, self._done = candidates, valid, done
        else:
            # Out-of-place updates preserve observations and done flags held by callers.
            self._candidates = self._candidates.index_copy(0, bins_indices, candidates)
            self._valid = self._valid.index_copy(0, bins_indices, valid)
            self._done = self._done.index_copy(0, bins_indices, done)


def _pad_items(
    items: Float32[Tensor, "n 3"], length: int
) -> Float32[Tensor, "length 3"]:
    """The first ``length`` items, padded with zero rows ("no item") if fewer."""
    padded = torch.zeros(length, 3, dtype=items.dtype, device=items.device)
    count = min(len(items), length)
    padded[:count] = items[:count]
    return padded


def _is_integer(dtype: torch.dtype) -> bool:
    """True for torch integer dtypes (bool is not an integer here)."""
    return not (dtype.is_floating_point or dtype.is_complex or dtype == torch.bool)

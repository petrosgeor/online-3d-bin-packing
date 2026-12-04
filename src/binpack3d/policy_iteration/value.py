"""A value network that scores 3D afterstates with attention over tokens."""

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor, nn


class AfterstateTokens(nn.Module):
    """Turn each afterstate into readout, packed-box and lookahead-item tokens."""

    waiting_times: Int64[Tensor, " k-1"]
    """Waiting time of each known item slot: how many placements must happen
    before the item in that slot can be selected."""

    def __init__(self, lookahead: int, selection_window: int, width: int = 64) -> None:
        super().__init__()
        if not 1 <= selection_window <= lookahead:
            raise ValueError("selection_window must be in 1..lookahead")
        self.lookahead = lookahead
        self.selection_window = selection_window

        self.packed_boxes_projection = nn.Linear(6, width)
        self.lookahead_items_projection = nn.Linear(3, width)
        self.readout_token = nn.Parameter(torch.zeros(width))

        # Slot numbers are one-based: slots 1 through m are already selectable.
        item_slots: Int64[Tensor, " k-1"] = torch.arange(1, lookahead)
        waiting_times: Int64[Tensor, " k-1"] = (
            item_slots - selection_window
        ).clamp_min(0)
        max_waiting_time = max(0, lookahead - 1 - selection_window)
        self.waiting_time_embedding = nn.Embedding(max_waiting_time + 1, width)
        self.register_buffer("waiting_times", waiting_times, persistent=False)

    def forward(
        self,
        packed_boxes: Float32[Tensor, "N max_items 6"],
        packed_boxes_count: Int64[Tensor, " N"],
        lookahead_items: Float32[Tensor, "N k 3"],
        bin_size: Float32[Tensor, " 3"],
    ) -> tuple[Float32[Tensor, "N max_items+k D"], Bool[Tensor, "N max_items+k"]]:
        """Return the token sequence and a padding mask where True means ignore."""
        if lookahead_items.shape[1] != self.lookahead:
            raise ValueError(
                f"expected {self.lookahead} item slots, got {lookahead_items.shape[1]}"
            )
        N, max_items, _ = packed_boxes.shape

        # The readout is one learned vector, the same for every afterstate, and
        # always visible.
        readout_tokens: Float32[Tensor, "N D"] = self.readout_token.expand(N, -1)
        readout_tokens_padding: Bool[Tensor, "N 1"] = packed_boxes_count.new_zeros(
            (N, 1), dtype=torch.bool
        )

        # Normalize both corners by the bin sides. Only the first
        # packed_boxes_count rows hold a box; the rows after them are padding.
        corner_scale: Float32[Tensor, " 6"] = torch.cat([bin_size, bin_size])
        packed_boxes_tokens: Float32[Tensor, "N max_items D"] = (
            self.packed_boxes_projection(packed_boxes / corner_scale)
        )
        packed_boxes_rows: Int64[Tensor, " max_items"] = torch.arange(
            max_items, device=packed_boxes.device
        )
        packed_boxes_padding: Bool[Tensor, "N max_items"] = (
            packed_boxes_rows[None, :] >= packed_boxes_count[:, None]
        )

        # Drop the unrevealed slot. Any zero rows left in the window are empty.
        known_lookahead_items: Float32[Tensor, "N k-1 3"] = lookahead_items[:, :-1, :]
        lookahead_items_tokens: Float32[Tensor, "N k-1 D"] = (
            self.lookahead_items_projection(known_lookahead_items / bin_size)
            + self.waiting_time_embedding(self.waiting_times)
        )
        lookahead_items_padding: Bool[Tensor, "N k-1"] = (
            known_lookahead_items == 0
        ).all(dim=-1)

        tokens: Float32[Tensor, "N max_items+k D"] = torch.cat(
            [readout_tokens.unsqueeze(1), packed_boxes_tokens, lookahead_items_tokens],
            dim=1,
        )
        padding_mask: Bool[Tensor, "N max_items+k"] = torch.cat(
            [readout_tokens_padding, packed_boxes_padding, lookahead_items_padding],
            dim=1,
        )
        return tokens, padding_mask


class ValueNetwork(nn.Module):
    """Scores afterstates: the predicted fill gained until the episode ends.

    Three stages. ``AfterstateTokens`` turns an afterstate into a sequence of
    tokens. The encoder lets every token attend to every other visible token.
    The head reads one number from the readout token, position 0.

    The packed boxes carry no position, so their order does not change the
    value. The known items carry their waiting time, so their order changes it
    exactly where the selection window makes it matter.

    Dropout is 0: the network gives the same value in training and evaluation
    mode, so the greedy policy scores afterstates the same way in both.

    Args:
        lookahead: number of item slots k in the input, k >= 1.
        selection_window: number of selectable items m, 1 <= m <= k.
        width: size D of every token.
        num_layers: number of encoder layers.
        num_heads: attention heads per layer; must divide ``width``.
        feedforward_width: hidden size of the feed-forward part of each layer.
    """

    def __init__(
        self,
        lookahead: int,
        selection_window: int,
        width: int = 64,
        num_layers: int = 2,
        num_heads: int = 4,
        feedforward_width: int = 128,
    ) -> None:
        super().__init__()
        self.tokens = AfterstateTokens(lookahead, selection_window, width)
        self.lookahead = lookahead
        self.selection_window = selection_window

        # Each layer normalizes before its attention and feed-forward parts
        # (norm_first), so one more normalization follows the last layer.
        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=feedforward_width,
            dropout=0.0,
            batch_first=True,  # tokens are (N, sequence, D)
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.value_head = nn.Linear(width, 1)

    # Remember that N stands for the total number of afterstates and *not* the
    # number parallel environments (each one proccesed independently)
    def forward(
        self,
        packed_boxes: Float32[Tensor, "N max_items 6"],
        packed_boxes_count: Int64[Tensor, " N"],
        lookahead_items: Float32[Tensor, "N k 3"],
        bin_size: Float32[Tensor, " 3"],
    ) -> Float32[Tensor, " N"]:
        """Return the predicted remaining fill of each afterstate.

        ``packed_boxes`` holds the low and high corner of each packed box; only
        the first ``packed_boxes_count`` rows are read. ``lookahead_items``
        holds ``(dx, dy, dz)`` per slot, with a zero row for an empty slot and
        for the last slot, the item that has not arrived.
        """

        # Keep only the first n rows, n = the largest count in the batch. The
        # rows after them are padding in every afterstate, so attention masks
        # them everywhere and the readout never sees them: the values do not
        # change, and the sequence shrinks from max_items + k to n + k tokens.
        n = int(packed_boxes_count.max())
        used_boxes: Float32[Tensor, "N n 6"] = packed_boxes[:, :n, :]

        tokens: Float32[Tensor, "N n+k D"]
        padding: Bool[Tensor, "N n+k"]
        tokens, padding = self.tokens(
            packed_boxes=used_boxes,
            packed_boxes_count=packed_boxes_count,
            lookahead_items=lookahead_items,
            bin_size=bin_size,
        )

        # True in ``padding`` marks a token that attention must ignore.
        contextualized_tokens: Float32[Tensor, "N n+k D"] = self.encoder(
            tokens, src_key_padding_mask=padding
        )

        readout_token: Float32[Tensor, "N D"] = contextualized_tokens[:, 0, :]
        predicted_values: Float32[Tensor, " N"] = self.value_head(
            readout_token
        ).squeeze(-1)
        return predicted_values

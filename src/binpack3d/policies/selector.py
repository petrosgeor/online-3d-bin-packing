"""Select a window item by scoring its contextualized state token."""

import json
import math
from pathlib import Path

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor, nn


class SelectorTokens(nn.Module):
    """Represent a decision state as the floor, packed boxes and all k items.

    Packed boxes carry their coordinates but no sequence position. Each
    item embeds the number of placements until it enters the selection window.
    """

    waiting_times: Int64[Tensor, " k"]

    def __init__(self, lookahead: int, selection_window: int, width: int = 128) -> None:
        super().__init__()
        if not 1 <= selection_window <= lookahead:
            raise ValueError("selection_window must be in 1..lookahead")
        if width < 1:
            raise ValueError("width must be at least 1")
        self.lookahead = lookahead
        self.floor_token = nn.Parameter(torch.zeros(width))
        self.packed_boxes_projection = nn.Linear(6, width)
        self.lookahead_items_projection = nn.Linear(3, width)

        # One-based slots 1 through m are already selectable.
        slots = torch.arange(1, lookahead + 1)
        waiting_times = (slots - selection_window).clamp_min(0)
        self.register_buffer("waiting_times", waiting_times, persistent=False)
        self.waiting_time_embedding = nn.Embedding(
            lookahead - selection_window + 1, width
        )

    def forward(
        self,
        packed_boxes: Float32[Tensor, "B n 6"],
        packed_boxes_count: Int64[Tensor, " B"],
        lookahead_items: Float32[Tensor, "B k 3"],
        bin_size: Float32[Tensor, " 3"],
    ) -> tuple[Float32[Tensor, "B n+k+1 D"], Bool[Tensor, "B n+k+1"]]:
        """Return state tokens and a padding mask where True means ignore."""
        B, n, _ = packed_boxes.shape
        if lookahead_items.shape != (B, self.lookahead, 3):
            raise ValueError(f"expected {self.lookahead} item slots per bin")

        floor: Float32[Tensor, "B 1 D"] = self.floor_token.expand(B, 1, -1)
        floor_padding = packed_boxes_count.new_zeros((B, 1), dtype=torch.bool)

        corner_scale = torch.cat([bin_size, bin_size])
        boxes: Float32[Tensor, "B n D"] = self.packed_boxes_projection(
            packed_boxes / corner_scale
        )
        rows = torch.arange(n, device=packed_boxes.device)
        box_padding = rows[None, :] >= packed_boxes_count[:, None]

        items: Float32[Tensor, "B k D"] = self.lookahead_items_projection(
            lookahead_items / bin_size
        ) + self.waiting_time_embedding(self.waiting_times)
        item_padding = (lookahead_items == 0).all(dim=-1)

        tokens = torch.cat([floor, boxes, items], dim=1)
        padding = torch.cat([floor_padding, box_padding, item_padding], dim=1)
        return tokens, padding


class SelectorNetwork(nn.Module):
    """Score the first m items using the entire visible window as context.

    The encoder treats packed boxes as a set. Swapping two selectable items
    swaps their logits because their waiting time is zero and they share a head.
    """

    def __init__(
        self,
        lookahead: int,
        selection_window: int,
        width: int = 128,
        num_encoder_layers: int = 3,
        num_heads: int = 4,
        feedforward_width: int = 256,
    ) -> None:
        super().__init__()
        if num_encoder_layers < 1:
            raise ValueError("num_encoder_layers must be at least 1")
        if num_heads < 1 or width % num_heads != 0:
            raise ValueError("num_heads must be positive and divide width")
        if feedforward_width < 1:
            raise ValueError("feedforward_width must be at least 1")
        self.lookahead = lookahead
        self.selection_window = selection_window
        self.tokens = SelectorTokens(lookahead, selection_window, width)

        layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=feedforward_width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )
        self.logit_head = nn.Linear(width, 1)

    def forward(
        self,
        packed_boxes: Float32[Tensor, "B max_items 6"],
        packed_boxes_count: Int64[Tensor, " B"],
        lookahead_items: Float32[Tensor, "B k 3"],
        item_feasible: Bool[Tensor, "B m"],
        bin_size: Float32[Tensor, " 3"],
    ) -> Float32[Tensor, "B m"]:
        """Return one logit per selectable slot, with -inf for infeasible items.

        A terminal bin has all -inf logits. Callers must exclude these rows
        before normalizing the logits or choosing an action.
        """
        B, max_items, _ = packed_boxes.shape
        m = self.selection_window
        if item_feasible.shape != (B, m):
            raise ValueError(f"expected item_feasible of shape ({B}, {m})")
        if packed_boxes_count.shape != (B,):
            raise ValueError("expected one packed_boxes_count per bin")
        if ((packed_boxes_count < 0) | (packed_boxes_count > max_items)).any():
            raise ValueError(f"packed_boxes_count must be in 0..{max_items}")

        # Drop box rows that are padding in every bin.
        n = int(packed_boxes_count.max()) if B else 0
        tokens, padding = self.tokens(
            packed_boxes[:, :n], packed_boxes_count, lookahead_items, bin_size
        )
        encoded: Float32[Tensor, "B seq D"] = self.encoder(
            tokens, src_key_padding_mask=padding
        )

        # The floor and n box tokens precede the window. Infeasible items
        # still provide context, so feasibility only masks the final scores.
        selectable: Float32[Tensor, "B m D"] = encoded[:, 1 + n : 1 + n + m]
        logits = self.logit_head(selectable).squeeze(-1)
        return logits.masked_fill(~item_feasible, -torch.inf)


def load_selector(
    checkpoint_path: Path,
    lookahead: int,
    selection_window: int,
    bin_size: tuple[float, float, float],
    device: str | torch.device,
) -> SelectorNetwork:
    """Load a frozen selector trained for this window and bin geometry."""
    config_path = checkpoint_path.parent / "config.json"
    cfg = json.loads(config_path.read_text())
    if cfg.get("kind") != "selector":
        raise ValueError(f"expected selector config in {config_path}")
    if (cfg["lookahead"], cfg["selection_window"]) != (lookahead, selection_window):
        raise ValueError(
            f"selector has k={cfg['lookahead']}, m={cfg['selection_window']}, "
            f"expected k={lookahead}, m={selection_window}"
        )
    saved_bin = cfg["bin_size"]
    if len(saved_bin) != 3 or not all(
        math.isclose(a, b, rel_tol=0.0, abs_tol=1e-6)
        for a, b in zip(saved_bin, bin_size, strict=True)
    ):
        raise ValueError(
            f"selector has bin_size {tuple(saved_bin)}, expected {bin_size}"
        )

    selector = SelectorNetwork(
        lookahead=lookahead,
        selection_window=selection_window,
        width=cfg["width"],
        num_encoder_layers=cfg["enc_layers"],
        num_heads=cfg["num_heads"],
        feedforward_width=cfg["feedforward_width"],
    ).to(device)
    selector.load_state_dict(
        torch.load(checkpoint_path, map_location=device, weights_only=True)
    )
    selector.eval()
    selector.requires_grad_(False)
    return selector

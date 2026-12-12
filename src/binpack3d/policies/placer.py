"""A placer network that scores 3D candidate placements by cross-attention."""

import json
import math
from pathlib import Path

import torch
from jaxtyping import Bool, Float32, Int64
from torch import Tensor, nn

from binpack3d.env.environment import Observation


class StateTokens(nn.Module):
    """Turn each decision state into floor, packed-box and window-item tokens.

    The packed boxes carry no positional encoding, and among the ``k`` visible
    items only the selected ``active_item`` receives a learned role vector.
    Both the packed boxes and the remaining ``k - 1`` window items are
    therefore treated as unordered sets.
    """

    def __init__(self, lookahead: int, width: int = 128) -> None:
        super().__init__()
        if lookahead < 1:
            raise ValueError(f"lookahead must be at least 1, got {lookahead}")
        if width < 1:
            raise ValueError(f"width must be at least 1, got {width}")
        self.lookahead = lookahead
        self.width = width

        self.packed_boxes_projection = nn.Linear(6, width)
        self.lookahead_items_projection = nn.Linear(3, width)
        self.floor_token = nn.Parameter(torch.zeros(width))
        self.active_item_embedding = nn.Parameter(torch.empty(width))
        nn.init.normal_(self.active_item_embedding, std=0.02)

    def forward(
        self,
        packed_boxes: Float32[Tensor, "B n 6"],
        packed_boxes_count: Int64[Tensor, " B"],
        lookahead_items: Float32[Tensor, "B k 3"],
        active_item: Int64[Tensor, " B"],
        bin_size: Float32[Tensor, " 3"],
    ) -> tuple[Float32[Tensor, "B n+k+1 D"], Bool[Tensor, "B n+k+1"]]:
        """Return the state token sequence and padding mask (True = ignore)."""
        if lookahead_items.shape[1] != self.lookahead:
            raise ValueError(
                f"expected {self.lookahead} item slots, got {lookahead_items.shape[1]}"
            )
        if ((active_item < 0) | (active_item >= self.lookahead)).any():
            raise ValueError(
                f"active_item must be in 0..{self.lookahead - 1}, "
                f"got min={int(active_item.min())}, max={int(active_item.max())}"
            )

        B, n, _ = packed_boxes.shape
        k = self.lookahead
        device = packed_boxes.device

        if ((packed_boxes_count < 0) | (packed_boxes_count > n)).any():
            raise ValueError(
                f"packed_boxes_count must be in 0..{n}, "
                f"got min={int(packed_boxes_count.min())}, "
                f"max={int(packed_boxes_count.max())}"
            )

        # Position 0: learned floor/bin token, always visible so empty bins
        # (n == 0) never leave attention with an all-masked sequence.
        floor_tokens: Float32[Tensor, "B 1 D"] = self.floor_token.view(1, 1, -1).expand(
            B, 1, -1
        )
        floor_padding: Bool[Tensor, "B 1"] = packed_boxes_count.new_zeros(
            (B, 1), dtype=torch.bool
        )

        # Positions 1 .. n: placed boxes, normalized by the bin sides.
        corner_scale: Float32[Tensor, " 6"] = torch.cat([bin_size, bin_size])
        packed_boxes_tokens: Float32[Tensor, "B n D"] = self.packed_boxes_projection(
            packed_boxes / corner_scale
        )
        packed_boxes_rows: Int64[Tensor, " n"] = torch.arange(n, device=device)
        packed_boxes_padding: Bool[Tensor, "B n"] = (
            packed_boxes_rows[None, :] >= packed_boxes_count[:, None]
        )

        # Positions n + 1 .. n + k: all k visible items. Only active_item gets
        # the learned active marker; the other k - 1 slots are symmetric.
        item_slots: Int64[Tensor, " k"] = torch.arange(k, device=device)
        is_active: Bool[Tensor, "B k"] = item_slots[None, :] == active_item[:, None]
        lookahead_items_tokens: Float32[Tensor, "B k D"] = (
            self.lookahead_items_projection(lookahead_items / bin_size)
            + is_active.unsqueeze(-1).to(lookahead_items.dtype)
            * self.active_item_embedding
        )
        lookahead_items_padding: Bool[Tensor, "B k"] = (lookahead_items == 0).all(
            dim=-1
        )

        tokens: Float32[Tensor, "B n+k+1 D"] = torch.cat(
            [floor_tokens, packed_boxes_tokens, lookahead_items_tokens], dim=1
        )
        padding_mask: Bool[Tensor, "B n+k+1"] = torch.cat(
            [floor_padding, packed_boxes_padding, lookahead_items_padding], dim=1
        )
        return tokens, padding_mask


class CrossAttentionBlock(nn.Module):
    """Pre-LN cross-attention from candidate queries to encoded state tokens.

    Contains no self-attention across candidates, so each candidate is scored
    independently of all other candidates in O(C * seq) time.
    """

    def __init__(
        self,
        width: int,
        num_heads: int,
        feedforward_width: int,
    ) -> None:
        super().__init__()
        if width < 1:
            raise ValueError(f"width must be at least 1, got {width}")
        if num_heads < 1 or width % num_heads != 0:
            raise ValueError(
                f"width ({width}) must be divisible by num_heads ({num_heads})"
            )
        if feedforward_width < 1:
            raise ValueError(
                f"feedforward_width must be at least 1, got {feedforward_width}"
            )

        self.cross_attn_norm = nn.LayerNorm(width)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=width,
            num_heads=num_heads,
            dropout=0.0,
            batch_first=True,
        )
        self.ffn_norm = nn.LayerNorm(width)
        self.ffn = nn.Sequential(
            nn.Linear(width, feedforward_width),
            nn.ReLU(),
            nn.Linear(feedforward_width, width),
        )

    def forward(
        self,
        queries: Float32[Tensor, "B C D"],
        memory: Float32[Tensor, "B seq D"],
        memory_padding: Bool[Tensor, "B seq"],
    ) -> Float32[Tensor, "B C D"]:
        """Cross-attend candidate queries to state memory and apply the FFN."""
        normed: Float32[Tensor, "B C D"] = self.cross_attn_norm(queries)
        attended: Float32[Tensor, "B C D"]
        attended, _ = self.cross_attn(
            normed,
            memory,
            memory,
            key_padding_mask=memory_padding,
            need_weights=False,
        )
        queries = queries + attended
        queries = queries + self.ffn(self.ffn_norm(queries))
        return queries


class PlacerNetwork(nn.Module):
    """Scores candidate placements of a chosen item in a single forward pass.

    Three stages:
    1. ``StateTokens`` builds ``[floor_token, packed_boxes, lookahead_items]``
       after trimming all-padding box rows to the batch's largest box count.
    2. Self-attention encoder contextualizes the state tokens once per state.
    3. Candidate cross-attention decoder lets each proposed landed box attend
       to the encoded state (without candidate-to-candidate self-attention)
       and outputs one scalar logit per candidate, with ``-inf`` on invalid
       entries.

    Dropout is 0, so training and evaluation modes produce identical logits.

    Args:
        lookahead: number of visible item slots ``k``, ``k >= 1``.
        width: token width ``D``.
        num_encoder_layers: number of self-attention layers over the state.
        num_decoder_layers: number of cross-attention blocks over candidates.
        num_heads: attention heads per layer; must divide ``width``.
        feedforward_width: hidden size of the feed-forward layers.
    """

    def __init__(
        self,
        lookahead: int,
        width: int = 128,
        num_encoder_layers: int = 3,
        num_decoder_layers: int = 2,
        num_heads: int = 4,
        feedforward_width: int = 256,
    ) -> None:
        super().__init__()
        if num_encoder_layers < 1:
            raise ValueError(
                f"num_encoder_layers must be at least 1, got {num_encoder_layers}"
            )
        if num_decoder_layers < 1:
            raise ValueError(
                f"num_decoder_layers must be at least 1, got {num_decoder_layers}"
            )
        if num_heads < 1 or width % num_heads != 0:
            raise ValueError(
                f"width ({width}) must be divisible by num_heads ({num_heads})"
            )
        if feedforward_width < 1:
            raise ValueError(
                f"feedforward_width must be at least 1, got {feedforward_width}"
            )

        self.lookahead = lookahead
        self.width = width
        self.tokens = StateTokens(lookahead, width)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=num_heads,
            dim_feedforward=feedforward_width,
            dropout=0.0,
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer,
            num_layers=num_encoder_layers,
            norm=nn.LayerNorm(width),
            enable_nested_tensor=False,
        )

        self.candidate_projection = nn.Linear(6, width)
        self.decoder_layers = nn.ModuleList(
            [
                CrossAttentionBlock(width, num_heads, feedforward_width)
                for _ in range(num_decoder_layers)
            ]
        )
        self.decoder_norm = nn.LayerNorm(width)
        self.logit_head = nn.Linear(width, 1)

    def encode_state(
        self,
        packed_boxes: Float32[Tensor, "B max_items 6"],
        packed_boxes_count: Int64[Tensor, " B"],
        lookahead_items: Float32[Tensor, "B k 3"],
        active_item: Int64[Tensor, " B"],
        bin_size: Float32[Tensor, " 3"],
    ) -> tuple[Float32[Tensor, "B seq D"], Bool[Tensor, "B seq"]]:
        """Encode the floor, placed boxes and window items once per state."""
        max_items = packed_boxes.shape[1]
        if ((packed_boxes_count < 0) | (packed_boxes_count > max_items)).any():
            raise ValueError(
                f"packed_boxes_count must be in 0..{max_items}, "
                f"got min={int(packed_boxes_count.min())}, "
                f"max={int(packed_boxes_count.max())}"
            )

        # Drop trailing box rows that are padding across the entire batch.
        n = int(packed_boxes_count.max()) if packed_boxes_count.numel() > 0 else 0
        used_boxes: Float32[Tensor, "B n 6"] = packed_boxes[:, :n, :]

        tokens: Float32[Tensor, "B n+k+1 D"]
        padding: Bool[Tensor, "B n+k+1"]
        tokens, padding = self.tokens(
            packed_boxes=used_boxes,
            packed_boxes_count=packed_boxes_count,
            lookahead_items=lookahead_items,
            active_item=active_item,
            bin_size=bin_size,
        )
        memory: Float32[Tensor, "B n+k+1 D"] = self.encoder(
            tokens, src_key_padding_mask=padding
        )
        return memory, padding

    def score_candidates(
        self,
        memory: Float32[Tensor, "B seq D"],
        memory_padding: Bool[Tensor, "B seq"],
        candidates: Float32[Tensor, "B C 6"],
        candidate_valid: Bool[Tensor, "B C"],
        bin_size: Float32[Tensor, " 3"],
    ) -> Float32[Tensor, "B C"]:
        """Cross-attend candidate boxes to encoded state memory and return logits."""
        corner_scale: Float32[Tensor, " 6"] = torch.cat([bin_size, bin_size])
        queries: Float32[Tensor, "B C D"] = self.candidate_projection(
            candidates / corner_scale
        )
        for layer in self.decoder_layers:
            queries = layer(queries, memory, memory_padding)

        raw_logits: Float32[Tensor, "B C"] = self.logit_head(
            self.decoder_norm(queries)
        ).squeeze(-1)
        return raw_logits.masked_fill(~candidate_valid, -torch.inf)

    def forward(
        self,
        packed_boxes: Float32[Tensor, "B max_items 6"],
        packed_boxes_count: Int64[Tensor, " B"],
        lookahead_items: Float32[Tensor, "B k 3"],
        active_item: Int64[Tensor, " B"],
        candidates: Float32[Tensor, "B C 6"],
        candidate_valid: Bool[Tensor, "B C"],
        bin_size: Float32[Tensor, " 3"],
    ) -> Float32[Tensor, "B C"]:
        """Return one placement logit per candidate, ``-inf`` where invalid."""
        memory, memory_padding = self.encode_state(
            packed_boxes=packed_boxes,
            packed_boxes_count=packed_boxes_count,
            lookahead_items=lookahead_items,
            active_item=active_item,
            bin_size=bin_size,
        )
        return self.score_candidates(
            memory=memory,
            memory_padding=memory_padding,
            candidates=candidates,
            candidate_valid=candidate_valid,
            bin_size=bin_size,
        )


def placer_actions(
    network: PlacerNetwork,
    obs: Observation,
    bin_size: Float32[Tensor, " 3"],
    item_slot: int = 0,
    selection_window: int = 1,
) -> Int64[Tensor, " B"]:
    """Pick each bin's highest-logit legal placement for ``item_slot`` in one pass.

    Returns flat candidate indices into ``obs.candidates`` ready for
    ``env.step``. Runs without gradients; ``network`` must be on the device of
    ``obs``.

    Raises:
        ValueError: if ``selection_window < 1``, ``item_slot`` is out of range,
            ``obs.valid`` does not divide evenly by ``selection_window``, or any
            bin has no legal candidate for ``item_slot``.
    """
    if selection_window < 1:
        raise ValueError(f"selection_window must be at least 1, got {selection_window}")
    if not 0 <= item_slot < selection_window:
        raise ValueError(
            f"item_slot must be in 0..{selection_window - 1}, got {item_slot}"
        )
    if item_slot >= network.lookahead:
        raise ValueError(
            f"item_slot ({item_slot}) must be < network.lookahead ({network.lookahead})"
        )
    if obs.valid.shape[1] % selection_window != 0:
        raise ValueError(
            f"candidate table width ({obs.valid.shape[1]}) is not divisible by "
            f"selection_window ({selection_window})"
        )

    B = obs.boxes.shape[0]
    device = obs.boxes.device
    c_per_item = obs.valid.shape[1] // selection_window
    start = item_slot * c_per_item
    stop = start + c_per_item

    slot_valid: Bool[Tensor, "B c_item"] = obs.valid[:, start:stop]
    slot_cands: Float32[Tensor, "B c_item 6"] = obs.candidates[:, start:stop]

    has_valid: Bool[Tensor, " B"] = slot_valid.any(dim=1)
    if not has_valid.all():
        bins = (~has_valid).nonzero().flatten().tolist()
        raise ValueError(
            f"bins {bins} have no valid candidate for item_slot {item_slot}"
        )

    # Pack each bin's legal candidates contiguously up to max_cands.
    pairs: Int64[Tensor, "N 2"] = slot_valid.nonzero()
    bin_idx: Int64[Tensor, " N"] = pairs[:, 0]
    local_idx: Int64[Tensor, " N"] = pairs[:, 1]
    lengths: Int64[Tensor, " B"] = slot_valid.sum(dim=1)
    max_cands = int(lengths.max())
    starts: Int64[Tensor, " B"] = lengths.cumsum(dim=0) - lengths

    pos: Int64[Tensor, " C"] = torch.arange(max_cands, device=device)
    cand_valid: Bool[Tensor, "B C"] = pos[None, :] < lengths[:, None]
    flat_pos: Int64[Tensor, "B C"] = (starts[:, None] + pos[None, :]).clamp_max(
        len(pairs) - 1
    )
    cand_flat_idx: Int64[Tensor, "B C"] = start + local_idx[flat_pos]
    cand_boxes: Float32[Tensor, "B C 6"] = torch.where(
        cand_valid[:, :, None],
        slot_cands[bin_idx[flat_pos], local_idx[flat_pos]],
        0.0,
    )
    active_item: Int64[Tensor, " B"] = torch.full(
        (B,), item_slot, dtype=torch.int64, device=device
    )

    with torch.no_grad():
        logits: Float32[Tensor, "B C"] = network(
            obs.boxes,
            obs.count,
            obs.items,
            active_item,
            cand_boxes,
            cand_valid,
            bin_size,
        )
        best: Int64[Tensor, " B"] = logits.argmax(dim=-1)
    return cand_flat_idx[torch.arange(B, device=device), best]


def load_placer(
    checkpoint_path: Path,
    lookahead: int,
    bin_size: tuple[float, float, float],
    device: str | torch.device,
) -> PlacerNetwork:
    """Load a frozen ``PlacerNetwork`` from ``checkpoint_path`` and check its config."""
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"placer checkpoint not found: {checkpoint_path}")
    config_path = checkpoint_path.parent / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"placer config not found: {config_path}")

    cfg = json.loads(config_path.read_text())
    kind = cfg.get("kind")
    if kind is not None and kind != "placer":
        raise ValueError(
            f"expected placer config kind 'placer', got {kind!r} in {config_path}"
        )
    placer_lookahead = int(cfg["lookahead"])
    if placer_lookahead != lookahead:
        raise ValueError(
            f"placer has lookahead {placer_lookahead}, run requested {lookahead}"
        )
    placer_bin = cfg["bin_size"]
    if (
        len(placer_bin) != 3
        or len(bin_size) != 3
        or not all(
            math.isclose(float(a), float(b), rel_tol=0.0, abs_tol=1e-6)
            for a, b in zip(placer_bin, bin_size, strict=True)
        )
    ):
        raise ValueError(
            f"placer has bin_size {tuple(placer_bin)}, run requested {bin_size}"
        )

    placer = PlacerNetwork(
        lookahead=placer_lookahead,
        width=int(cfg["width"]),
        num_encoder_layers=int(cfg["enc_layers"]),
        num_decoder_layers=int(cfg["dec_layers"]),
        num_heads=int(cfg["num_heads"]),
        feedforward_width=int(cfg["feedforward_width"]),
    ).to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    placer.load_state_dict(state_dict)
    placer.eval()
    placer.requires_grad_(False)
    return placer

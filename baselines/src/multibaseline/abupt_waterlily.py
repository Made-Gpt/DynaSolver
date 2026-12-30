"""WaterLily conditioning wrapper around the official Anchored-Branched UPT.

The official ``AnchoredBranchedUPT`` consumes geometry coordinates, surface
anchors/queries and volume anchors/queries, but has no field-feature input.
This wrapper keeps every official attention/pooling/decoder module unchanged
and adds one input projection: each volume token receives the previous
volume-state feature at its lattice position, which is added to the official
volume positional embedding before the shared blocks.  Surface query tokens
remain position-only and receive information through the official
geometry/cross/split attention, exactly as in the DrivAerML formulation.
"""

from __future__ import annotations

import importlib
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[2]


def _load_official_model_type():
    source_dir = str(ROOT / "vendor" / "ab-upt" / "src")
    if source_dir not in sys.path:
        sys.path.insert(0, source_dir)
    module = importlib.import_module("model")
    return module.AnchoredBranchedUPT


class WaterLilyABUPT(nn.Module):
    """Conditioned AB-UPT used for the WaterLily one-step transition task.

    The internal backbone is the official AnchoredBranchedUPT with all its
    parameters; the only extra trainable module is ``volume_state_encoder``.
    """

    def __init__(
        self,
        *,
        output_dim_surface: int = 4,
        output_dim_volume: int = 4,
        dim: int = 192,
        state_channels: int = 9,
        geometry_depth: int = 1,
        num_heads: int = 3,
        num_surface_blocks: int = 6,
        num_volume_blocks: int = 6,
        radius: float = 0.25,
        blocks: str = "pscscs",
    ) -> None:
        super().__init__()
        model_type = _load_official_model_type()
        self.backbone = model_type(
            ndim=3,
            input_dim=3,
            output_dim_surface=output_dim_surface,
            output_dim_volume=output_dim_volume,
            dim=dim,
            geometry_depth=geometry_depth,
            num_heads=num_heads,
            num_surface_blocks=num_surface_blocks,
            num_volume_blocks=num_volume_blocks,
            radius=radius,
            blocks=blocks,
        )
        self.dim = dim
        self.state_channels = int(state_channels)
        self.volume_state_encoder = nn.Sequential(
            nn.Linear(self.state_channels, dim),
            nn.SiLU(),
            nn.Linear(dim, dim),
        )

    def forward(
        self,
        *,
        geometry_position: torch.Tensor,
        geometry_supernode_idx: torch.Tensor,
        surface_anchor_position: torch.Tensor,
        volume_anchor_position: torch.Tensor,
        surface_query_position: torch.Tensor,
        volume_query_position: torch.Tensor,
        volume_condition: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """Run the official AB-UPT forward with volume state conditioning.

        All official submodules and their attention/pooling code are reused
        verbatim.  This method only injects the learned state projection into
        the volume positional embedding and returns raw decoder outputs for the
        full anchor+query lists instead of the vendor field names.
        """
        backbone = self.backbone
        surface_position_all = torch.cat(
            (surface_anchor_position, surface_query_position), dim=1
        )
        volume_position_all = torch.cat(
            (volume_anchor_position, volume_query_position), dim=1
        )
        num_surface_anchor_positions = surface_anchor_position.size(1)
        num_volume_anchor_positions = volume_anchor_position.size(1)
        split_size = [
            num_surface_anchor_positions,
            surface_query_position.size(1),
            num_volume_anchor_positions,
            volume_query_position.size(1),
        ]

        geometry_rope = backbone.rope(
            geometry_position[geometry_supernode_idx].unsqueeze(0)
        )
        rope_surface_all = backbone.rope(surface_position_all)
        rope_volume_all = backbone.rope(volume_position_all)
        rope_all = torch.cat([rope_surface_all, rope_volume_all], dim=1)
        geometry_attn_kwargs = {"freqs": geometry_rope}
        surface_decoder_attn_kwargs = {
            "num_anchor_tokens": num_surface_anchor_positions,
            "freqs": rope_surface_all,
        }
        volume_decoder_attn_kwargs = {
            "num_anchor_tokens": num_volume_anchor_positions,
            "freqs": rope_volume_all,
        }
        geometry_perceiver_attn_kwargs = {
            "q_freqs": rope_all,
            "k_freqs": geometry_rope,
        }
        shared_attn_kwargs = {"freqs": rope_all}

        x = backbone.encoder(
            input_pos=geometry_position,
            supernode_idx=geometry_supernode_idx,
            batch_idx=None,
        )
        for block in backbone.geometry_blocks:
            x = block(x, attn_kwargs=geometry_attn_kwargs)
        geometry_encoding = x

        surface_all_pos_embed = backbone.surface_bias(
            backbone.pos_embed(surface_position_all)
        )
        volume_all_pos_embed = backbone.volume_bias(
            backbone.pos_embed(volume_position_all)
        )
        if volume_condition is not None:
            if volume_condition.ndim == 2:
                volume_condition = volume_condition.unsqueeze(0)
            if volume_condition.shape[1] != volume_position_all.shape[1]:
                raise ValueError(
                    "volume_condition must match the anchor+query volume token count; "
                    f"got {volume_condition.shape} vs {volume_position_all.shape}"
                )
            volume_all_pos_embed = volume_all_pos_embed + self.volume_state_encoder(
                volume_condition
            )

        x = torch.cat([surface_all_pos_embed, volume_all_pos_embed], dim=1)
        for block in backbone.blocks:
            block_name = type(block).__name__
            if block_name == "TransformerBlock":
                x = block(
                    x,
                    attn_kwargs=dict(split_size=split_size, **shared_attn_kwargs),
                )
            elif block_name == "PerceiverBlock":
                x = block(
                    q=x,
                    kv=geometry_encoding,
                    attn_kwargs=geometry_perceiver_attn_kwargs,
                )
            else:
                raise NotImplementedError(block_name)

        x_surface, x_volume = x.split(
            [
                split_size[0] + split_size[1],
                split_size[2] + split_size[3],
            ],
            dim=1,
        )
        for block in backbone.surface_blocks:
            x_surface = block(
                x_surface, attn_kwargs=dict(**surface_decoder_attn_kwargs)
            )
        surface_out = backbone.surface_decoder(x_surface)
        for block in backbone.volume_blocks:
            x_volume = block(
                x_volume, attn_kwargs=dict(**volume_decoder_attn_kwargs)
            )
        volume_out = backbone.volume_decoder(x_volume)
        return {
            "surface": surface_out[0],
            "volume": volume_out[0],
        }

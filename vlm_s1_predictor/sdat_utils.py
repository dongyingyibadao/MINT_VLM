"""SDAT (MultiScaleVQVAE) utilities for offline S1 target extraction."""

import os
import sys
import yaml
import torch

# Ensure the MINT lerobot_policy_mint src is importable
_MINT_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "lerobot_policy_mint", "src")
)
if _MINT_SRC not in sys.path:
    sys.path.insert(0, _MINT_SRC)

from lerobot_policy_mint.mint_utils import MultiScaleVQVAE  # noqa: E402


def build_sdat(config_path: str, ckpt_path: str, device: str = "cpu") -> MultiScaleVQVAE:
    """Build and load a frozen SDAT tokenizer from config + checkpoint.

    Args:
        config_path: Path to MINT-official-tokenize/config.yaml
        ckpt_path:   Path to ms_vqvae.pth checkpoint
        device:      Target device ('cpu' or 'cuda')

    Returns:
        Frozen MultiScaleVQVAE instance.
    """
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    mcfg = cfg["model_cfg"]
    qcfg = cfg["quant_cfg"]

    sdat = MultiScaleVQVAE(
        seq_dim=mcfg["action_dim"],
        codebook_size=mcfg["codebook_size"],
        codebook_dim=mcfg["codebook_dim"],
        ch=mcfg["ch"],
        ch_mult=tuple(mcfg["ch_mult"]),
        patch_nums=tuple(qcfg["patch_nums"]),
        beta=qcfg.get("beta", 0.25),
        using_znorm=qcfg.get("znorm", True),
        quant_conv_ks=qcfg.get("quant_conv_ks", 3),
        quant_resi=qcfg.get("quant_resi", 0.5),
        share_quant_resi=qcfg.get("share_quant_resi", 0),
        dropout=mcfg.get("dropout", 0.0),
        patchwise=mcfg.get("patchwise", None),
    ).to(device)

    sdat.load_vqvae_weights(ckpt_path)
    sdat.eval()
    for p in sdat.parameters():
        p.requires_grad_(False)

    return sdat


@torch.no_grad()
def extract_s1_embedding(
    sdat: MultiScaleVQVAE,
    action_chunk_BT7: torch.Tensor,
) -> torch.Tensor:
    """Compute scale-0 (S1) quantized embedding from an action chunk.

    Args:
        sdat:              Frozen MultiScaleVQVAE on same device as input.
        action_chunk_BT7:  (B, T, 7) float32 action tensor.

    Returns:
        s1_emb: (B, codebook_dim) float32 — scale-0 VQ embedding.
    """
    idx_Bl_list = sdat.inp_to_idxBl(action_chunk_BT7)  # list[(B, l_i)]
    s1_idx = idx_Bl_list[0]                             # (B, 1) — patch_num[0] = 1
    s1_emb = sdat.quantizer.embedding(s1_idx).mean(dim=1)  # (B, codebook_dim)
    return s1_emb.float()


@torch.no_grad()
def extract_f_embedding(
    sdat: MultiScaleVQVAE,
    action_chunk_BT7: torch.Tensor,
) -> torch.Tensor:
    """Compute the raw encoder output f (pre-quantization) from an action chunk.

    Args:
        sdat:              Frozen MultiScaleVQVAE on same device as input.
        action_chunk_BT7:  (B, T, 7) float32 action tensor.

    Returns:
        f_flat: (B, f_dim) float32 — flattened encoder output, f_dim = Cvae * max(patch_nums).
    """
    x = action_chunk_BT7
    if sdat.patchwise_embed is not None:
        x = sdat.patchwise_embed(x)
    f = sdat.quant_conv(sdat.encoder(x))  # (B, Cvae, H)
    return f.flatten(1).float()


@torch.no_grad()
def quantize_f_to_indices(
    sdat: MultiScaleVQVAE,
    f_flat: torch.Tensor,
) -> list:
    """Quantize a flattened f embedding through SDAT's multi-scale VQ codebook.

    Args:
        sdat:    Frozen MultiScaleVQVAE.
        f_flat:  (B, f_dim) float32.

    Returns:
        idx_list: list of (B, patch_num_i) LongTensors, one per scale.
    """
    B = f_flat.shape[0]
    f_BCH = f_flat.view(B, sdat.Cvae, sdat.patch_nums[-1])
    return sdat.quantizer.f_to_idxBl_or_fhat(f_BCH, to_fhat=False)


@torch.no_grad()
def decode_f_to_actions(
    sdat: MultiScaleVQVAE,
    f_flat: torch.Tensor,
) -> torch.Tensor:
    """Decode a flattened f embedding back to action space via SDAT decoder.

    Args:
        sdat:    Frozen MultiScaleVQVAE.
        f_flat:  (B, f_dim) float32.

    Returns:
        actions: (B, T, 7) float32 reconstructed actions.
    """
    B = f_flat.shape[0]
    f_BCH = f_flat.view(B, sdat.Cvae, sdat.patch_nums[-1])
    rec = sdat.decoder(sdat.post_quant_conv(f_BCH))
    if sdat.patchwise_proj is not None:
        rec = sdat.patchwise_proj(rec)  # (B, T, 8) = [pos3, rot3, grip_logits2]
        pos_rot = rec[..., :6]
        grip = rec[..., 6:].argmax(dim=-1, keepdim=True).float()
        return torch.cat([pos_rot, grip], dim=-1)
    return rec

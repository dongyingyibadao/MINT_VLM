"""VLM-based f-embedding predictor.

Architecture:
  Input  : N_vis frames (4 × SigLIP patches = 4×256 = 1024 tokens) + task text
  Encoder: PaliGemma (SigLIP vision tower + Gemma-2B LM) with LoRA on q/v_proj
  Pool   : masked mean-pool over all valid tokens
  Head   : Linear(2048, 128)  →  predicted f embedding (encoder output before VQ)

Weight source: huangrm/pi05_base (pi0.5 base checkpoint)
"""

import math
import os
import sys
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Ensure MINT src is on the path so we can import modeling_mint helpers
_MINT_SRC = os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", "lerobot_policy_mint", "src")
)
if _MINT_SRC not in sys.path:
    sys.path.insert(0, _MINT_SRC)

# These imports require lerobot to be installed (or the lerobot_policy_mint package).
# We import them lazily inside __init__ to allow the module to load without lerobot.
from lerobot_policy_mint.modeling_mint import (  # noqa: E402
    PaliGemmaWithExpertModel,
    get_gemma_config,
    make_att_2d_masks,
)

from vlm_s1_predictor.config import VLMTrainConfig  # noqa: E402


class VLMForFPrediction(nn.Module):
    """PaliGemma + LoRA adapter → f embedding predictor.

    Forward signature:
        frames         (B, N_vis, 3, H, W)  float32  [-1, 1]
        input_ids      (B, max_text_len)     int64
        attention_mask (B, max_text_len)     bool
        → pred_f       (B, f_dim)           float32
    """

    def __init__(self, config: VLMTrainConfig, init_lora: bool = True):
        super().__init__()
        self.config = config

        # ------------------------------------------------------------------
        # 1. Build PaliGemma backbone (Gemma-2B vision+language)
        #    We also instantiate a Gemma-300M action expert (pi05_base arch)
        #    but immediately discard it after weight loading.
        # ------------------------------------------------------------------
        pg_cfg = get_gemma_config("gemma_2b")
        ae_cfg = get_gemma_config("gemma_300m")

        self._pg = PaliGemmaWithExpertModel(
            vlm_config=pg_cfg,
            action_expert_config=ae_cfg,
            use_adarms=[False, False],
            precision=config.dtype,
            image_size=config.image_size,
        )

        # ------------------------------------------------------------------
        # 2. Load pretrained weights from pi05_base
        # ------------------------------------------------------------------
        if config.pretrained_vlm:
            self._load_vlm_weights(config.pretrained_vlm)

        # ------------------------------------------------------------------
        # 3. Drop the action expert — not used in our forward pass
        # ------------------------------------------------------------------
        del self._pg.gemma_expert
        self._pg.gemma_expert = None  # type: ignore[assignment]

        # ------------------------------------------------------------------
        # 4. Freeze / unfreeze based on finetune_mode
        # ------------------------------------------------------------------
        if config.finetune_mode == "full":
            # Full fine-tuning: freeze vision tower, unfreeze language model
            for p in self._pg.paligemma.model.vision_tower.parameters():
                p.requires_grad_(False)
        else:
            # LoRA mode: freeze everything, then inject LoRA adapters
            for p in self._pg.paligemma.parameters():
                p.requires_grad_(False)

        # ------------------------------------------------------------------
        # 5. Inject LoRA into the language model (only in LoRA mode)
        # ------------------------------------------------------------------
        if config.finetune_mode == "lora" and init_lora and config.lora_r > 0:
            self._apply_lora(config)

        # ------------------------------------------------------------------
        # 6. Projection head  (always float32 for stability)
        # ------------------------------------------------------------------
        self.proj = nn.Linear(config.vlm_hidden_size, config.f_dim)
        nn.init.xavier_uniform_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    # ------------------------------------------------------------------
    # Weight loading
    # ------------------------------------------------------------------

    def _load_vlm_weights(self, pretrained_path: str) -> None:
        """Download model.safetensors from HF hub, extract PaliGemma weights."""
        from safetensors.torch import load_file
        from transformers.utils import cached_file

        print(f"Resolving weights: {pretrained_path} ...")
        resolved = cached_file(pretrained_path, "model.safetensors")
        state_dict = load_file(resolved)

        # The checkpoint keys have prefix "paligemma_with_expert.paligemma.*"
        # Our PaliGemmaWithExpertModel stores the same sub-tree under "paligemma.*"
        PREFIX = "paligemma_with_expert.paligemma."
        pg_sd: Dict[str, torch.Tensor] = {}
        for k, v in state_dict.items():
            if k.startswith(PREFIX):
                pg_sd[k[len(PREFIX):]] = v

        if not pg_sd:
            print(
                "WARNING: No keys matched prefix 'paligemma_with_expert.paligemma.*'. "
                "Proceeding without loading pretrained weights."
            )
            return

        missing, unexpected = self._pg.paligemma.load_state_dict(pg_sd, strict=False)
        print(
            f"Loaded {len(pg_sd)} PaliGemma keys.  "
            f"Missing: {len(missing)}  Unexpected: {len(unexpected)}"
        )
        if missing:
            print(f"  First missing: {missing[:3]}")

    # ------------------------------------------------------------------
    # LoRA injection
    # ------------------------------------------------------------------

    def _apply_lora(self, config: VLMTrainConfig) -> None:
        """Wrap the GemmaModel language backbone with LoRA adapters."""
        from peft import LoraConfig, get_peft_model

        lora_config = LoraConfig(
            r=config.lora_r,
            lora_alpha=config.lora_alpha,
            target_modules=config.lora_target_modules,
            lora_dropout=config.lora_dropout,
            bias="none",
            # No task_type → generic PeftModel.forward = direct base model call
        )

        # language_model is GemmaModel, accessed via paligemma.model.language_model
        lm = self._pg.paligemma.model.language_model
        lm_peft = get_peft_model(lm, lora_config)
        # Update the reference so forward calls go through the LoRA wrapper
        self._pg.paligemma.model.language_model = lm_peft
        lm_peft.print_trainable_parameters()

    # ------------------------------------------------------------------
    # Convenience accessors
    # ------------------------------------------------------------------

    @property
    def language_model(self) -> nn.Module:
        """The (possibly LoRA-wrapped) GemmaModel."""
        return self._pg.paligemma.model.language_model

    def embed_image(self, img: torch.Tensor) -> torch.Tensor:
        """SigLIP encoding: (B, 3, H, W) → (B, num_patches, hidden_size)."""
        return self._pg.embed_image(img)

    def embed_language_tokens(self, tokens: torch.Tensor) -> torch.Tensor:
        """Token embedding: (B, L) → (B, L, hidden_size)."""
        return self._pg.embed_language_tokens(tokens)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward(
        self,
        frames: torch.Tensor,           # (B, N_vis, 3, H, W)
        input_ids: torch.Tensor,         # (B, max_text_len)
        attention_mask: torch.Tensor,    # (B, max_text_len) bool
    ) -> torch.Tensor:
        """
        Returns:
            pred_f: (B, f_dim) float32
        """
        B, N_vis, C, H, W = frames.shape
        device = frames.device

        # ------------------------------------------------------------------
        # 1. Visual tokens  — one SigLIP encoding per frame
        # ------------------------------------------------------------------
        img_token_list = []
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            for i in range(N_vis):
                emb = self.embed_image(frames[:, i])   # (B, num_patches, hidden)
                img_token_list.append(emb)
        n_img_tokens = N_vis * img_token_list[0].shape[1]  # N_vis * 256

        # ------------------------------------------------------------------
        # 2. Language tokens (scaled by sqrt(hidden_size) as in MINT)
        # ------------------------------------------------------------------
        txt_emb = self.embed_language_tokens(input_ids)         # (B, L, hidden)
        txt_emb = txt_emb * math.sqrt(float(txt_emb.shape[-1]))

        # ------------------------------------------------------------------
        # 3. Concatenate: [img_frame0 | img_frame1 | ... | text_tokens]
        # ------------------------------------------------------------------
        all_tokens = torch.cat(img_token_list + [txt_emb], dim=1)  # (B, S, hidden)

        # ------------------------------------------------------------------
        # 4. Padding mask  (True = valid token)
        # ------------------------------------------------------------------
        img_pad = torch.ones(B, n_img_tokens, dtype=torch.bool, device=device)
        pad_masks = torch.cat([img_pad, attention_mask], dim=1)  # (B, S)

        # ------------------------------------------------------------------
        # 5. Attention mask — all prefix tokens are bidirectional (att=0)
        # ------------------------------------------------------------------
        att_masks = torch.zeros_like(pad_masks, dtype=torch.bool)  # all bidirectional

        # ------------------------------------------------------------------
        # 6. Build 2D attention mask and position_ids (same convention as MINT)
        #    make_att_2d_masks returns bool (B, S, S); True = can attend
        # ------------------------------------------------------------------
        att_2d = make_att_2d_masks(pad_masks, att_masks)  # (B, S, S) bool
        position_ids = torch.cumsum(pad_masks.long(), dim=1) - 1  # (B, S)
        att_4d = att_2d[:, None, :, :]                             # (B, 1, S, S)

        # ------------------------------------------------------------------
        # 7. Run through the (LoRA-wrapped) GemmaModel
        # ------------------------------------------------------------------
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            lm_out = self.language_model(
                inputs_embeds=all_tokens,
                attention_mask=att_4d,
                position_ids=position_ids,
                use_cache=False,
            )
        hidden = lm_out.last_hidden_state  # (B, S, hidden_size)

        # ------------------------------------------------------------------
        # 8. Masked mean-pool over all valid tokens
        # ------------------------------------------------------------------
        mask_f = pad_masks.float().unsqueeze(-1)  # (B, S, 1)
        pooled = (hidden * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1e-8)
        # pooled: (B, hidden_size)

        # ------------------------------------------------------------------
        # 9. Project to f embedding space
        # ------------------------------------------------------------------
        pred_f = self.proj(pooled.float())  # (B, f_dim)
        return pred_f

    # ------------------------------------------------------------------
    # Loss
    # ------------------------------------------------------------------

    def compute_loss(
        self,
        pred_f: torch.Tensor,    # (B, D)
        target_f: torch.Tensor,  # (B, D)
        mse_weight: float = 1.0,
        cosine_weight: float = 0.3,
    ) -> Dict[str, torch.Tensor]:
        """Combined MSE + cosine loss."""
        pred = pred_f.float()
        target = target_f.float().to(pred.device)
        mse = F.mse_loss(pred, target)
        cos = 1.0 - F.cosine_similarity(pred, target, dim=-1).mean()
        total = mse_weight * mse + cosine_weight * cos
        return {
            "loss": total,
            "mse": mse.detach(),
            "cosine": cos.detach(),
        }

    # ------------------------------------------------------------------
    # Optimizer parameter groups
    # ------------------------------------------------------------------

    def trainable_param_groups(
        self,
        lora_lr: float,
        proj_lr: float,
        weight_decay: float,
        full_ft_lr: float = None,
    ) -> List[dict]:
        """Return param groups separating backbone params from projection head."""
        proj_ids = set(id(p) for p in self.proj.parameters())
        backbone_params, proj_params = [], []
        for p in self.parameters():
            if not p.requires_grad:
                continue
            if id(p) in proj_ids:
                proj_params.append(p)
            else:
                backbone_params.append(p)

        backbone_lr = full_ft_lr if (self.config.finetune_mode == "full" and full_ft_lr) else lora_lr
        return [
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": weight_decay},
            {"params": proj_params, "lr": proj_lr, "weight_decay": 0.0},
        ]

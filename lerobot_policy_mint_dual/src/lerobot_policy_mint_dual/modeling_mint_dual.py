#!/usr/bin/env python
"""Dual-mode autoregressive VLM policy: tokenizer (4-frame) + policy (1-frame) modes."""

import math
import os
import re
from collections import deque
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from typing_extensions import Unpack

from lerobot.configs.policies import PreTrainedConfig
from lerobot.policies.pretrained import PreTrainedPolicy, T
from lerobot.utils.constants import (
    ACTION,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    OPENPI_ATTENTION_MASK_VALUE,
)

from lerobot_policy_mint.modeling_mint import (
    PaliGemmaWithExpertModel,
    make_att_2d_masks,
    pad_vector,
    resize_with_pad_torch,
    get_gemma_config,
    ActionSelectKwargs,
)
from lerobot_policy_mint.mint_utils import MultiScaleVQVAE, IntentionEnsembler

from .configuration_mint_dual import MINTDualConfig
from .processor_mint_dual import OBS_LANGUAGE_TOKENS_WITH_STATE, OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE


class MINTDualPytorch(nn.Module):
    """Core autoregressive model supporting dual-mode (tokenizer / policy) training."""

    def __init__(self, config: MINTDualConfig):
        super().__init__()
        self.config = config

        paligemma_config = get_gemma_config(config.paligemma_variant)
        action_expert_config = get_gemma_config(config.action_expert_variant)

        if config.image_resolution[0] != config.image_resolution[1]:
            raise ValueError(
                f"PaliGemma expects square image resolution, got: {config.image_resolution}"
            )

        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config,
            action_expert_config,
            use_adarms=[False, False],
            precision=config.dtype,
            image_size=config.image_resolution[0],
            train_expert_only=config.train_expert_only,
        )

        self.multi_scale_vqvae = MultiScaleVQVAE(
            seq_dim=config.max_action_dim,
            codebook_size=config.codebook_size,
            codebook_dim=config.codebook_dim,
            ch=config.ch,
            patch_nums=config.patch_nums,
            ch_mult=config.ch_mult,
            using_znorm=config.znorm,
            quant_conv_ks=config.quant_conv_ks,
            quant_resi=config.quant_resi,
            share_quant_resi=config.share_quant_resi,
            patchwise=config.patchwise,
        )

        self.sos_token = nn.Parameter(torch.zeros(1, 1, action_expert_config.width))
        self.vq_code_in_proj = nn.Linear(config.codebook_dim, action_expert_config.width)
        self.vq_code_out_proj = nn.Linear(action_expert_config.width, config.codebook_size)
        self.level_embs = nn.Embedding(len(config.patch_nums), action_expert_config.width)

        self.gradient_checkpointing_enabled = False

        if config.vqvae_name_or_path:
            self.multi_scale_vqvae.load_vqvae_weights(config.vqvae_name_or_path)

        for param in self.multi_scale_vqvae.parameters():
            param.requires_grad = False

    def gradient_checkpointing_enable(self):
        self.gradient_checkpointing_enabled = True
        self.paligemma_with_expert.paligemma.language_model.gradient_checkpointing = True
        self.paligemma_with_expert.paligemma.vision_tower.gradient_checkpointing = True
        self.paligemma_with_expert.gemma_expert.model.gradient_checkpointing = True

    def _apply_checkpoint(self, func, *args, **kwargs):
        if self.gradient_checkpointing_enabled and self.training:
            return torch.utils.checkpoint.checkpoint(
                func, *args, use_reentrant=False, preserve_rng_state=False, **kwargs
            )
        return func(*args, **kwargs)

    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, OPENPI_ATTENTION_MASK_VALUE)

    def embed_prefix(
        self, images, img_masks, tokens, masks
    ) -> tuple[Tensor, Tensor, Tensor]:
        """Embed images (multi-frame) and language tokens as bidirectional prefix."""
        embs = []
        pad_masks = []
        att_masks = []

        for img, img_mask in zip(images, img_masks, strict=True):
            def image_embed_func(img):
                return self.paligemma_with_expert.embed_image(img)

            img_emb = self._apply_checkpoint(image_embed_func, img)
            bsize, num_img_embs = img_emb.shape[:2]

            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        def lang_embed_func(tokens):
            lang_emb = self.paligemma_with_expert.embed_language_tokens(tokens)
            lang_emb_dim = lang_emb.shape[-1]
            return lang_emb * math.sqrt(lang_emb_dim)

        lang_emb = self._apply_checkpoint(lang_embed_func, tokens)
        embs.append(lang_emb)
        pad_masks.append(masks)

        num_lang_embs = lang_emb.shape[1]
        att_masks += [0] * num_lang_embs

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)

        bsize = pad_masks.shape[0]
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks

    def embed_suffix(self, actions):
        """Quantize actions with SDAT and prepare suffix for Expert Gemma."""
        idxBls_List = self.multi_scale_vqvae.inp_to_idxBl(actions)
        gt_idxBls = torch.cat(idxBls_List, dim=1)
        x_BLCv_wo_first_l = self.multi_scale_vqvae.quantizer.idxBl_to_next_scale_input(idxBls_List)

        sos_token = self.sos_token.expand(x_BLCv_wo_first_l.shape[0], self.config.patch_nums[0], -1)
        embs = [sos_token]
        pad_masks = []
        att_masks = []

        def vq_proj_func(vq_input):
            return self.vq_code_in_proj(vq_input)
        vq_code_emb = self._apply_checkpoint(vq_proj_func, x_BLCv_wo_first_l)

        embs.append(vq_code_emb)
        bsize, vq_code_dim = vq_code_emb.shape[:2]
        vq_code_mask = torch.ones(bsize, vq_code_dim + 1, dtype=torch.bool, device=vq_code_emb.device)
        pad_masks.append(vq_code_mask)

        for n in self.config.patch_nums:
            att_masks += [1] + [0] * (n - 1)

        repeats = torch.tensor(self.config.patch_nums, device=vq_code_emb.device)
        level_embs = torch.repeat_interleave(
            self.level_embs(torch.arange(len(repeats), device=vq_code_emb.device)),
            repeats, dim=0
        )

        embs = torch.cat(embs, dim=1) + level_embs
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=embs.dtype, device=embs.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))

        return embs, pad_masks, att_masks, gt_idxBls

    def forward(self, images, img_masks, tokens, masks, actions, mode: str) -> Tensor:
        """Training forward pass. Returns per-token loss (B, 7).

        Note: frame selection (tokenizer=4frames, policy=1frame) is handled by
        MINTDualPolicy._preprocess_images before calling this method.
        """
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, tokens, masks
        )
        suffix_embs, suffix_pad_masks, suffix_att_masks, gt_idxBls = self.embed_suffix(actions)

        target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        if target_dtype == torch.bfloat16:
            suffix_embs = suffix_embs.to(dtype=torch.bfloat16)
            prefix_embs = prefix_embs.to(dtype=torch.bfloat16)

        pad_masks = torch.cat([prefix_pad_masks, suffix_pad_masks], dim=1)
        att_masks = torch.cat([prefix_att_masks, suffix_att_masks], dim=1)

        att_2d_masks = make_att_2d_masks(pad_masks, att_masks)
        position_ids = torch.cumsum(pad_masks, dim=1) - 1
        att_2d_masks_4d = self._prepare_attention_masks_4d(att_2d_masks)

        def forward_func(prefix_embs, suffix_embs, att_2d_masks_4d, position_ids):
            (_, suffix_out), _ = self.paligemma_with_expert.forward(
                attention_mask=att_2d_masks_4d,
                position_ids=position_ids,
                past_key_values=None,
                inputs_embeds=[prefix_embs, suffix_embs],
                use_cache=False,
                adarms_cond=[None, None],
            )
            return suffix_out

        suffix_out = self._apply_checkpoint(
            forward_func, prefix_embs, suffix_embs, att_2d_masks_4d, position_ids
        )

        suffix_out = suffix_out[:, -sum(self.config.patch_nums):]
        suffix_out = suffix_out.to(dtype=torch.float32)

        def vq_out_proj_func(suffix_out):
            return self.vq_code_out_proj(suffix_out)

        vq_logits = self._apply_checkpoint(vq_out_proj_func, suffix_out)

        loss = F.cross_entropy(
            vq_logits.transpose(1, 2),
            gt_idxBls,
            reduction="none",
            label_smoothing=self.config.label_smooth if self.config.label_smooth > 0 else 0.0,
        )

        return loss

    def _to_standard_action_tensor(self, t: Tensor) -> Tensor:
        if t.shape[-1] == 8:
            gripper_class = torch.argmax(t[..., 6:8], dim=-1)
            gripper_value = gripper_class * 2 - 1
            gripper_value = gripper_value.unsqueeze(-1)
            return torch.cat([t[..., :6], gripper_value], dim=-1)
        return t

    @torch.no_grad()
    def sample_actions(
        self,
        images,
        img_masks,
        tokens,
        masks,
        mode: str,
        sample_top_k: int = 1,
        inject_s1_idx=None,
    ) -> tuple[Tensor, list[Tensor], Tensor | None]:
        """Inference: prefix → KV cache → AR generation → action decode.

        Note: frame selection is handled by the caller (_preprocess_images).
        """
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, tokens, masks
        )
        prefix_att_2d_masks = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_att_2d_masks_4d = self._prepare_attention_masks_4d(prefix_att_2d_masks)

        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"

        _, past_key_values = self.paligemma_with_expert.forward(
            attention_mask=prefix_att_2d_masks_4d,
            position_ids=prefix_position_ids,
            past_key_values=None,
            inputs_embeds=[prefix_embs, None],
            use_cache=True,
        )

        action_chunk, intention, idx_list = self._autoregressive_sample_kv_cache(
            prefix_pad_masks, past_key_values,
            sample_top_k=sample_top_k,
            inject_s1_idx=inject_s1_idx,
        )

        action_chunk = self._to_standard_action_tensor(action_chunk)
        return action_chunk, idx_list, intention

    @torch.no_grad()
    def _autoregressive_sample_kv_cache(
        self,
        prefix_pad_masks,
        past_key_values,
        sample_top_k: int = 1,
        inject_s1_idx=None,
    ):
        bsize, prefix_len = prefix_pad_masks.shape
        device = prefix_pad_masks.device
        patch_nums = self.config.patch_nums

        f_hat = torch.zeros(bsize, self.config.codebook_dim, patch_nums[-1], device=device)
        idx_list = []
        next_vq_input = self.sos_token.expand(bsize, patch_nums[0], -1)

        target_dtype = self.paligemma_with_expert.paligemma.language_model.layers[0].self_attn.q_proj.weight.dtype
        intention_vector = None
        quantizer = self.multi_scale_vqvae.quantizer

        for si, pn in enumerate(patch_nums):
            lvl_emb = self.level_embs(torch.tensor([si], device=device))
            curr_emb = (next_vq_input + lvl_emb.unsqueeze(1)).to(dtype=target_dtype)

            prev_suffix_len = sum(patch_nums[:si])

            prefix_att = prefix_pad_masks[:, None, :].expand(bsize, pn, prefix_len)
            if prev_suffix_len > 0:
                prev_suffix_att = torch.ones((bsize, pn, prev_suffix_len), device=device, dtype=torch.bool)
                past_att = torch.cat([prefix_att, prev_suffix_att], dim=2)
            else:
                past_att = prefix_att

            curr_att = torch.ones((bsize, pn, pn), device=device, dtype=torch.bool)
            full_att_masks = torch.cat([past_att, curr_att], dim=2)

            prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
            position_ids = prefix_offsets + prev_suffix_len + torch.arange(pn, device=device)[None, :]

            attention_mask_4d = self._prepare_attention_masks_4d(full_att_masks).to(dtype=target_dtype)

            suffix_outputs = self.paligemma_with_expert.gemma_expert.model.forward(
                attention_mask=attention_mask_4d,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=curr_emb,
                use_cache=True,
            )
            past_key_values = suffix_outputs.past_key_values

            logits = self.vq_code_out_proj(suffix_outputs.last_hidden_state.to(dtype=torch.float32))

            if si == 0 and inject_s1_idx is not None:
                idx_Bl = inject_s1_idx
            elif sample_top_k == 1:
                idx_Bl = logits.argmax(dim=-1)
            else:
                idx_Bl = self._sample_with_top_k(logits, top_k=sample_top_k)

            if si == 0:
                intention_vector = quantizer.embedding(idx_Bl).mean(dim=1).detach()

            idx_list.append(idx_Bl)

            h_B_C_pn = quantizer.embedding(idx_Bl).transpose(1, 2).contiguous()
            f_hat, next_token_map_vae = quantizer.get_next_autoregressive_input(
                si, len(patch_nums), f_hat, h_B_C_pn
            )

            if si < len(patch_nums) - 1:
                next_vq_input = self.vq_code_in_proj(next_token_map_vae.transpose(1, 2).contiguous())

        z_q = self.multi_scale_vqvae.post_quant_conv(f_hat)
        rec = self.multi_scale_vqvae.decoder(z_q)
        if self.multi_scale_vqvae.patchwise_proj is not None:
            rec = self.multi_scale_vqvae.patchwise_proj(rec)

        return rec, intention_vector, idx_list

    def _sample_with_top_k(self, logits_BlV: Tensor, top_k: int) -> Tensor:
        B, l, V = logits_BlV.shape
        idx_to_remove = logits_BlV < logits_BlV.topk(top_k, largest=True, sorted=False, dim=-1)[0].amin(dim=-1, keepdim=True)
        logits_BlV = logits_BlV.masked_fill(idx_to_remove, -torch.inf)
        return torch.multinomial(logits_BlV.softmax(dim=-1).view(-1, V), num_samples=1).view(B, l)


class MINTDualPolicy(PreTrainedPolicy):
    """Dual-mode autoregressive VLM policy for LeRobot."""

    config_class = MINTDualConfig
    name = "mint_dual"

    def __init__(self, config: MINTDualConfig, **kwargs):
        super().__init__(config)
        config.validate_features()
        self.config = config

        self.model = MINTDualPytorch(config)

        if config.gradient_checkpointing:
            self.model.gradient_checkpointing_enable()

        self.model.to(config.device)
        self.ensembler = IntentionEnsembler(
            horizon=config.chunk_size,
            n_action_steps=config.n_action_steps,
        )
        self._global_step = 0
        self.reset()

    def reset(self):
        self._action_queue = deque(maxlen=self.config.n_action_steps)
        self.ensembler.reset()

    def get_optim_params(self) -> dict:
        return self.parameters()

    @classmethod
    def from_pretrained(
        cls,
        pretrained_name_or_path: str | Path,
        *,
        config: PreTrainedConfig | None = None,
        **kwargs,
    ):
        """Load pretrained weights following official MINT pattern.

        Handles pi05_base format: PaliGemma (standard) + Expert (adaRMS layernorm).
        Expert adaRMS keys become unexpected (ignored), Expert layernorm uses random init.
        AR heads (sos_token, vq_code_in/out_proj, level_embs) are missing → random init.
        """
        if pretrained_name_or_path is None:
            raise ValueError("pretrained_name_or_path is required")

        if config is None:
            config = PreTrainedConfig.from_pretrained(
                pretrained_name_or_path=pretrained_name_or_path,
                **kwargs,
            )
        elif config.codebook_size is None:
            import json
            ckpt_config_path = Path(pretrained_name_or_path) / "config.json"
            if ckpt_config_path.exists():
                with open(ckpt_config_path) as f:
                    saved_cfg = json.load(f)
                vqvae_keys = [
                    "codebook_size", "codebook_dim", "ch", "ch_mult", "patch_nums",
                    "znorm", "quant_conv_ks", "quant_resi", "share_quant_resi", "patchwise",
                    "vqvae_name_or_path",
                ]
                for key in vqvae_keys:
                    if key in saved_cfg and saved_cfg[key] is not None:
                        setattr(config, key, saved_cfg[key])
                print(f"[MINTDual] Loaded VQVAE config from checkpoint: {ckpt_config_path}")

        model = cls(config, **kwargs)

        try:
            from transformers.utils import cached_file
            from safetensors.torch import load_file

            resolved_file = cached_file(
                pretrained_name_or_path,
                "model.safetensors",
                cache_dir=kwargs.get("cache_dir"),
                force_download=kwargs.get("force_download", False),
                resume_download=kwargs.get("resume_download"),
                proxies=kwargs.get("proxies"),
                use_auth_token=kwargs.get("use_auth_token"),
                revision=kwargs.get("revision"),
                local_files_only=kwargs.get("local_files_only", False),
            )
            original_state_dict = load_file(resolved_file)
            print(f"[MINTDual] Loaded state dict from {resolved_file}")
        except Exception as e:
            print(f"[MINTDual] Could not load state dict: {e}")
            print("[MINTDual] Returning model without pretrained weights")
            return model

        fixed_state_dict = model._fix_pytorch_state_dict_keys(original_state_dict)

        remapped_state_dict = {}
        for key, value in fixed_state_dict.items():
            if not key.startswith("model."):
                remapped_state_dict[f"model.{key}"] = value
            else:
                remapped_state_dict[key] = value

        missing_keys, unexpected_keys = model.load_state_dict(remapped_state_dict, strict=False)

        print(f"[MINTDual] Missing keys: {len(missing_keys)}, Unexpected keys: {len(unexpected_keys)}")
        if missing_keys:
            ar_missing = [k for k in missing_keys if any(x in k for x in ["sos_token", "vq_code_in_proj", "vq_code_out_proj", "level_embs"])]
            ln_missing = [k for k in missing_keys if "layernorm" in k]
            other_missing = [k for k in missing_keys if k not in ar_missing and k not in ln_missing]
            if ar_missing:
                print(f"  AR heads (random init): {len(ar_missing)} keys")
            if ln_missing:
                print(f"  LayerNorm (random init): {len(ln_missing)} keys")
            if other_missing:
                print(f"  Other missing: {len(other_missing)} keys")
                for k in other_missing[:5]:
                    print(f"    - {k}")

        if not missing_keys and not unexpected_keys:
            print("[MINTDual] All keys loaded successfully!")

        return model

    def _fix_pytorch_state_dict_keys(self, state_dict):
        """Fix state dict keys for compatibility (same as official MINT)."""
        fixed_state_dict = {}
        for key, value in state_dict.items():
            new_key = key
            if re.match(
                r"paligemma_with_expert\.gemma_expert\.model\.layers\.\d+\.(input_layernorm|post_attention_layernorm)\.weight",
                key,
            ):
                fixed_state_dict[new_key] = value
                continue
            if re.match(r"paligemma_with_expert\.gemma_expert\.model\.norm\.weight", key):
                fixed_state_dict[new_key] = value
                continue
            if key.startswith("action_time_mlp_in.") or key.startswith("action_time_mlp_out."):
                continue
            if key.startswith("state_proj."):
                continue
            fixed_state_dict[new_key] = value
        return fixed_state_dict

    def forward(self, batch: dict[str, Tensor], reduction: str = "mean") -> tuple[Tensor, dict]:
        """Training forward — called by lerobot-train each step."""
        self._global_step += 1

        mode = self._resolve_training_mode()

        images, img_masks = self._preprocess_images(batch, mode=mode)

        # Select language tokens based on mode:
        # - policy mode uses tokens_with_state (discretized state embedded in prompt)
        # - tokenizer mode uses plain tokens (no state)
        if mode == "policy" and OBS_LANGUAGE_TOKENS_WITH_STATE in batch:
            tokens = batch[OBS_LANGUAGE_TOKENS_WITH_STATE]
            masks = batch[OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE]
        else:
            tokens = batch[OBS_LANGUAGE_TOKENS]
            masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        actions = self.prepare_action(batch)

        losses = self.model.forward(images, img_masks, tokens, masks, actions, mode=mode)

        loss_dict = {"mode": mode, "step": self._global_step}
        count = 0
        for level, sn in enumerate(self.config.patch_nums):
            level_loss = losses[:, count:count + sn]
            loss_dict[f"loss_S{level + 1}"] = level_loss.mean().item()
            count += sn

        if reduction == "none":
            per_sample_loss = losses.mean(dim=1)
            loss_dict["loss"] = per_sample_loss.mean().item()
            return per_sample_loss, loss_dict
        else:
            loss = losses.mean()
            loss_dict["loss"] = loss.item()
            return loss, loss_dict

    def _resolve_training_mode(self) -> str:
        """Resolve the training mode for the current step based on config.training_mode."""
        training_mode = self.config.training_mode

        if training_mode == "tokenizer_only":
            return "tokenizer"
        elif training_mode == "policy_only":
            return "policy"
        elif training_mode == "curriculum":
            if self._global_step <= self.config.curriculum_switch_step:
                return "tokenizer"
            else:
                if self._global_step == self.config.curriculum_switch_step + 1:
                    print(f"[Curriculum] Phase 2 starts at step {self._global_step} (switch_step={self.config.curriculum_switch_step})")
                return "tokenizer" if torch.rand(1).item() < self.config.mixed_tokenizer_ratio else "policy"
        else:
            raise ValueError(
                f"Unknown training_mode: '{training_mode}'. "
                f"Must be one of: 'curriculum', 'tokenizer_only', 'policy_only'"
            )

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], **kwargs: Unpack[ActionSelectKwargs]) -> Tensor:
        self.eval()

        if len(self._action_queue) == 0:
            actions, _, intentions = self.predict_action_chunk(batch, **kwargs)
            if intentions is not None:
                self.ensembler.add_chunk(actions, intentions)
            else:
                self.ensembler.add_chunk(actions)
            ensembled_actions = self.ensembler.get_ensembled_actions()
            self._action_queue.extend(ensembled_actions.transpose(0, 1))

        return self._action_queue.popleft()

    @torch.no_grad()
    def predict_action_chunk(self, batch: dict[str, Tensor], **kwargs) -> tuple[Tensor, list, Tensor | None]:
        self.eval()
        images, img_masks = self._preprocess_images(batch, mode="policy")

        # Inference always uses policy mode → use state-augmented tokens
        if OBS_LANGUAGE_TOKENS_WITH_STATE in batch:
            tokens = batch[OBS_LANGUAGE_TOKENS_WITH_STATE]
            masks = batch[OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE]
        else:
            tokens = batch[OBS_LANGUAGE_TOKENS]
            masks = batch[OBS_LANGUAGE_ATTENTION_MASK]

        actions, idx_list, intentions = self.model.sample_actions(
            images, img_masks, tokens, masks,
            mode="policy",
            sample_top_k=kwargs.get("sample_top_k", 1),
        )

        original_action_dim = self.config.output_features[ACTION].shape[0]
        actions = actions[:, :, :original_action_dim]

        return actions, idx_list, intentions

    def prepare_action(self, batch):
        actions = pad_vector(batch[ACTION], self.config.max_action_dim)
        return actions

    def _preprocess_images(self, batch: dict[str, Tensor], mode: str = "tokenizer") -> tuple[list[Tensor], list[Tensor]]:
        """Process multi-frame images from LeRobot batch.

        LeRobot provides (B, N_frames, C, H, W) when observation_delta_indices is set.
        In tokenizer mode we use all N_frames; in policy mode only the first frame.
        """
        images = []
        img_masks = []
        device = next(self.parameters()).device

        present_img_keys = [key for key in self.config.image_features if key in batch]
        missing_img_keys = [key for key in self.config.image_features if key not in batch]

        if len(present_img_keys) == 0:
            raise ValueError(
                f"All image features missing from batch. (batch: {batch.keys()}) "
                f"(image_features: {self.config.image_features})"
            )

        for key in present_img_keys:
            img = batch[key]
            if img.device != device:
                img = img.to(device)
            if img.dtype != torch.float32:
                img = img.to(torch.float32)

            # img shape: (B, N_frames, C, H, W) or (B, C, H, W)
            if img.ndim == 5:
                B, N, C, H, W = img.shape
                if mode == "policy":
                    img = img[:, 0:1]
                    N = 1
                # Process each frame as a separate "camera"
                for fi in range(img.shape[1]):
                    frame = img[:, fi]  # (B, C, H, W)
                    frame = frame.permute(0, 2, 3, 1)  # (B, H, W, C)
                    if tuple(frame.shape[1:3]) != tuple(self.config.image_resolution):
                        frame = resize_with_pad_torch(frame, *self.config.image_resolution)
                    frame = frame * 2.0 - 1.0
                    frame = frame.permute(0, 3, 1, 2)  # (B, C, H, W)
                    images.append(frame)
                    img_masks.append(torch.ones(B, dtype=torch.bool, device=device))
            else:
                # Single frame: (B, C, H, W)
                is_channels_first = img.shape[1] == 3
                if is_channels_first:
                    img = img.permute(0, 2, 3, 1)
                if tuple(img.shape[1:3]) != tuple(self.config.image_resolution):
                    img = resize_with_pad_torch(img, *self.config.image_resolution)
                img = img * 2.0 - 1.0
                if is_channels_first:
                    img = img.permute(0, 3, 1, 2)
                images.append(img)
                img_masks.append(torch.ones(img.shape[0], dtype=torch.bool, device=device))

        for _ in range(len(missing_img_keys)):
            img = torch.ones_like(images[-1]) * -1
            mask = torch.zeros_like(img_masks[-1])
            images.append(img)
            img_masks.append(mask)

        return images, img_masks

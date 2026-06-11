#!/usr/bin/env python

import os
from dataclasses import dataclass, field

from omegaconf import OmegaConf
from lerobot.configs.policies import PreTrainedConfig
from lerobot.configs.types import FeatureType, NormalizationMode, PolicyFeature
from lerobot.optim.optimizers import AdamWConfig
from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig

DEFAULT_IMAGE_SIZE = 224


@PreTrainedConfig.register_subclass("mint_dual")
@dataclass
class MINTDualConfig(PreTrainedConfig):
    # --- Architecture ---
    paligemma_variant: str = "gemma_2b"
    action_expert_variant: str = "gemma_300m"
    dtype: str = "bfloat16"

    # --- Observation ---
    n_obs_steps: int = 1
    chunk_size: int = 16
    n_action_steps: int = 1
    max_state_dim: int = 32
    max_action_dim: int = 7
    image_resolution: tuple[int, int] = (DEFAULT_IMAGE_SIZE, DEFAULT_IMAGE_SIZE)
    tokenizer_max_length: int = 200
    empty_cameras: int = 0

    # --- Multi-frame (dual mode) ---
    n_tokenizer_frames: int = 4
    frame_offsets: list[int] = field(default_factory=lambda: [0, 5, 10, 15])

    # --- VQVAE ---
    vqvae_name_or_path: str | None = ""
    codebook_size: int | None = None
    codebook_dim: int | None = None
    ch: int | None = None
    ch_mult: list | None = None
    patch_nums: list | None = None
    znorm: bool | None = None
    quant_conv_ks: int | None = None
    quant_resi: float | None = None
    share_quant_resi: int | None = None
    patchwise: dict | None = None

    # --- Curriculum ---
    training_mode: str = "curriculum"  # "curriculum", "tokenizer_only", "policy_only"
    curriculum_switch_step: int = 30000
    mixed_tokenizer_ratio: float = 0.5

    # --- Fine-tuning ---
    train_expert_only: bool = False
    label_smooth: float = 0.0
    gradient_checkpointing: bool = True
    compile_model: bool = False
    compile_mode: str = "max-autotune"
    device: str | None = None

    # --- Optimizer ---
    optimizer_lr: float = 2.5e-4
    optimizer_betas: tuple[float, float] = (0.9, 0.95)
    optimizer_eps: float = 1e-8
    optimizer_weight_decay: float = 0.01
    optimizer_grad_clip_norm: float = 1.0

    # --- Scheduler ---
    scheduler_warmup_steps: int = 1_000
    scheduler_decay_steps: int = 30_000
    scheduler_decay_lr: float = 2.5e-5

    # --- Pretrained model paths ---
    tokenizer_name_or_path: str = "google/paligemma-3b-pt-224"

    # --- Normalization ---
    normalization_mapping: dict[str, NormalizationMode] = field(
        default_factory=lambda: {
            "VISUAL": NormalizationMode.IDENTITY,
            "STATE": NormalizationMode.QUANTILES,
            "ACTION": NormalizationMode.IDENTITY,
        }
    )

    def __post_init__(self):
        super().__post_init__()

        if self.vqvae_name_or_path:
            self._load_vqvae_runtime_config()
        elif self.pretrained_path is None:
            raise ValueError("`vqvae_name_or_path` is required.")

        if self.n_action_steps > self.chunk_size:
            raise ValueError(
                f"n_action_steps ({self.n_action_steps}) cannot be greater than chunk_size ({self.chunk_size})"
            )

        if self.paligemma_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid paligemma_variant: {self.paligemma_variant}")

        if self.action_expert_variant not in ["gemma_300m", "gemma_2b"]:
            raise ValueError(f"Invalid action_expert_variant: {self.action_expert_variant}")

    def _load_vqvae_runtime_config(self) -> None:
        if not self.vqvae_name_or_path:
            raise ValueError("`vqvae_name_or_path` is required.")

        checkpoint_path, config_path = self._resolve_vqvae_paths(self.vqvae_name_or_path)

        cfg = OmegaConf.to_container(OmegaConf.load(config_path), resolve=True)
        model_cfg = cfg.get("model_cfg", {})
        quant_cfg = cfg.get("quant_cfg", {})

        for key, value in {**model_cfg, **quant_cfg}.items():
            setattr(self, key, value)

        assert self.chunk_size == cfg.get("horizon"), "chunk size should align with vqvae horizon"
        self.vqvae_name_or_path = checkpoint_path

    def _resolve_vqvae_paths(self, input_path: str) -> tuple[str, str]:
        resolved_input = os.path.abspath(os.path.expanduser(input_path))

        if os.path.isfile(resolved_input):
            ckpt_path = resolved_input
            ckpt_dir = os.path.dirname(ckpt_path)
        elif os.path.isdir(resolved_input):
            ckpt_dir = resolved_input
            pth_files = sorted(
                [os.path.join(ckpt_dir, fn) for fn in os.listdir(ckpt_dir) if fn.endswith(".pth")]
            )
            if len(pth_files) == 0:
                raise FileNotFoundError(f"No .pth checkpoint found in directory: {ckpt_dir}")
            if len(pth_files) == 1:
                ckpt_path = pth_files[0]
            else:
                latest_path = os.path.join(ckpt_dir, "latest.pth")
                if os.path.isfile(latest_path):
                    ckpt_path = latest_path
                else:
                    raise ValueError(
                        f"Multiple .pth checkpoints in {ckpt_dir}, but latest.pth is missing."
                    )
        else:
            raise FileNotFoundError(f"Invalid checkpoint path: {input_path}")

        config_path = os.path.join(ckpt_dir, "config.yaml")
        if not os.path.isfile(config_path):
            raise FileNotFoundError(f"VQVAE runtime config not found: {config_path}")

        return ckpt_path, config_path

    def validate_features(self) -> None:
        for i in range(self.empty_cameras):
            key = f"observation.images.empty_camera_{i}"
            empty_camera = PolicyFeature(
                type=FeatureType.VISUAL,
                shape=(3, *self.image_resolution),
            )
            self.input_features[key] = empty_camera

        if "observation.state" not in self.input_features:
            state_feature = PolicyFeature(
                type=FeatureType.STATE,
                shape=(self.max_state_dim,),
            )
            self.input_features["observation.state"] = state_feature

        if "action" not in self.output_features:
            action_feature = PolicyFeature(
                type=FeatureType.ACTION,
                shape=(self.max_action_dim,),
            )
            self.output_features["action"] = action_feature

    def get_optimizer_preset(self) -> AdamWConfig:
        return AdamWConfig(
            lr=self.optimizer_lr,
            betas=self.optimizer_betas,
            eps=self.optimizer_eps,
            weight_decay=self.optimizer_weight_decay,
            grad_clip_norm=self.optimizer_grad_clip_norm,
        )

    def get_scheduler_preset(self):
        return CosineDecayWithWarmupSchedulerConfig(
            peak_lr=self.optimizer_lr,
            decay_lr=self.scheduler_decay_lr,
            num_warmup_steps=self.scheduler_warmup_steps,
            num_decay_steps=self.scheduler_decay_steps,
        )

    @property
    def observation_delta_indices(self) -> list[int] | None:
        return self.frame_offsets

    @property
    def action_delta_indices(self) -> list[int]:
        return list(range(self.chunk_size))

    @property
    def reward_delta_indices(self) -> None:
        return None

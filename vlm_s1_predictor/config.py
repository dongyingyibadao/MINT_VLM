"""Training configuration for VLM → f embedding predictor."""

from dataclasses import dataclass, field
from typing import List


@dataclass
class VLMTrainConfig:
    # ------------------------------------------------------------------ Data
    dataset_root: str = (
        "/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero"
    )
    f_targets_path: str = "./vlm_s1_predictor/f_targets.npz"

    # ----------------------------------------------------------------- SDAT
    sdat_ckpt: str = (
        "/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141"
        "/MINT/MINT-official-tokenize/ms_vqvae.pth"
    )
    sdat_config: str = (
        "/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141"
        "/MINT/MINT-official-tokenize/config.yaml"
    )

    # ------------------------------------------------------------------ VLM
    pretrained_vlm: str = "./pretrained_models/pi05_base"
    tokenizer_name: str = "./pretrained_models/paligemma-3b-pt-224"

    # ---------------------------------------------------------------- Sizes
    chunk_size: int = 16
    n_vis_frames: int = 4
    image_size: int = 224
    max_text_len: int = 64
    f_dim: int = 128             # SDAT encoder output: 32 channels * 4 positions
    vlm_hidden_size: int = 2048

    # --------------------------------------------------------- Finetune Mode
    finetune_mode: str = "lora"   # "lora" | "full"
    full_ft_lr: float = 2e-5      # LM learning rate for full fine-tuning

    # ----------------------------------------------------------------- LoRA
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj"]
    )

    # ----------------------------------------------------------------- Loss
    mse_weight: float = 1.0
    cosine_weight: float = 0.3

    # --------------------------------------------------------- Data Split
    train_ratio: float = 0.8
    split_seed: int = 42

    # -------------------------------------------------------------- Training
    batch_size: int = 16
    lr: float = 1e-4
    proj_lr: float = 5e-4
    weight_decay: float = 1e-4
    steps: int = 100000
    warmup_steps: int = 5000
    grad_clip: float = 1.0
    output_dir: str = "./outputs/vlm_f_lora"
    log_freq: int = 50
    save_freq: int = 5000
    eval_batch_size: int = 32
    num_workers: int = 4
    device: str = "cuda"
    dtype: str = "bfloat16"
    seed: int = 42

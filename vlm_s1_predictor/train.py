"""Training entry point for VLMForFPrediction (supports single-GPU and DDP multi-GPU).

Usage (from the MINT directory):

  # Step 0 (once): extract f targets
  python -m vlm_s1_predictor.extract_s1_targets

  # Step 1a: single-GPU train
  python -m vlm_s1_predictor.train

  # Step 1b: multi-GPU DDP train (e.g. 8 GPUs)
  torchrun --nproc_per_node=8 -m vlm_s1_predictor.train

Or override defaults with environment variables:
  DATASET_ROOT=...  F_TARGETS=...  OUTPUT_DIR=...  torchrun --nproc_per_node=8 -m vlm_s1_predictor.train
"""

import json
import math
import os
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

# Ensure repo root is importable when run with -m from MINT directory
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vlm_s1_predictor.config import VLMTrainConfig  # noqa: E402
from vlm_s1_predictor.dataset import build_dataloader  # noqa: E402
from vlm_s1_predictor.model import VLMForFPrediction  # noqa: E402


# ---------------------------------------------------------------------------
# Learning-rate schedule: linear warmup + cosine decay
# ---------------------------------------------------------------------------

def cosine_lr_lambda(step: int, warmup_steps: int, total_steps: int) -> float:
    if step < warmup_steps:
        return float(step) / max(1, warmup_steps)
    progress = float(step - warmup_steps) / max(1, total_steps - warmup_steps)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


# ---------------------------------------------------------------------------
# DDP helpers
# ---------------------------------------------------------------------------

def setup_ddp():
    """Initialize DDP if launched via torchrun. Returns (local_rank, world_size, is_ddp)."""
    if "RANK" in os.environ:
        dist.init_process_group(backend="nccl")
        local_rank = int(os.environ["LOCAL_RANK"])
        world_size = dist.get_world_size()
        torch.cuda.set_device(local_rank)
        return local_rank, world_size, True
    return 0, 1, False


def cleanup_ddp(is_ddp: bool):
    if is_ddp:
        dist.destroy_process_group()


def is_main_process(is_ddp: bool, local_rank: int) -> bool:
    return (not is_ddp) or (local_rank == 0)


# ---------------------------------------------------------------------------
# Main training function
# ---------------------------------------------------------------------------

def train(cfg: VLMTrainConfig) -> None:
    local_rank, world_size, is_ddp = setup_ddp()
    device = torch.device(f"cuda:{local_rank}")
    main = is_main_process(is_ddp, local_rank)

    if main:
        print(f"Training on {world_size} GPU(s), DDP={is_ddp}")
        print(f"Config: {cfg}")

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
    tokenizer.padding_side = "right"

    # ------------------------------------------------------------------
    # DataLoader (with DistributedSampler for DDP)
    # ------------------------------------------------------------------
    from vlm_s1_predictor.dataset import LiberoChunkDataset

    dataset = LiberoChunkDataset(
        dataset_root=cfg.dataset_root,
        f_targets_path=cfg.f_targets_path,
        tokenizer=tokenizer,
        chunk_size=cfg.chunk_size,
        n_vis_frames=cfg.n_vis_frames,
        image_size=cfg.image_size,
        max_text_len=cfg.max_text_len,
        split="train",
        train_ratio=cfg.train_ratio,
        split_seed=cfg.split_seed,
    )

    sampler = None
    shuffle = True
    if is_ddp:
        sampler = torch.utils.data.distributed.DistributedSampler(
            dataset, num_replicas=world_size, rank=local_rank, shuffle=True
        )
        shuffle = False

    dataloader = torch.utils.data.DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=shuffle,
        sampler=sampler,
        num_workers=cfg.num_workers,
        pin_memory=True,
        persistent_workers=(cfg.num_workers > 0),
        drop_last=True,
    )

    if main:
        print(f"Dataset size: {len(dataset):,} samples")
        print(f"Effective batch size: {cfg.batch_size * world_size}")

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    model = VLMForFPrediction(cfg).to(device)

    if is_ddp:
        model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)

    raw_model = model.module if is_ddp else model

    # ------------------------------------------------------------------
    # Optimizer with separate LR for backbone params and projection head
    # ------------------------------------------------------------------
    param_groups = raw_model.trainable_param_groups(
        lora_lr=cfg.lr,
        proj_lr=cfg.proj_lr,
        weight_decay=cfg.weight_decay,
        full_ft_lr=cfg.full_ft_lr,
    )
    optimizer = torch.optim.AdamW(param_groups, eps=1e-8)

    if main:
        n_trainable = sum(p.numel() for p in raw_model.parameters() if p.requires_grad)
        print(f"Finetune mode: {cfg.finetune_mode}, trainable params: {n_trainable:,}")

    # ------------------------------------------------------------------
    # LR scheduler (operates on step-level, not epoch-level)
    # ------------------------------------------------------------------
    lr_lambda = lambda step: cosine_lr_lambda(step, cfg.warmup_steps, cfg.steps)  # noqa: E731
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------
    if main:
        os.makedirs(cfg.output_dir, exist_ok=True)

    model.train()
    step = 0
    epoch = 0
    running_loss = 0.0
    running_mse = 0.0
    running_cos = 0.0

    while step < cfg.steps:
        epoch += 1
        if sampler is not None:
            sampler.set_epoch(epoch)

        for batch in dataloader:
            if step >= cfg.steps:
                break

            frames = batch["frames"].to(device, non_blocking=True)
            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            f_emb = batch["f_emb"].to(device, non_blocking=True)

            optimizer.zero_grad()

            pred_f = model(frames, input_ids, attention_mask)
            losses = raw_model.compute_loss(
                pred_f, f_emb,
                mse_weight=cfg.mse_weight,
                cosine_weight=cfg.cosine_weight,
            )
            losses["loss"].backward()

            if cfg.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    [p for g in optimizer.param_groups for p in g["params"]],
                    cfg.grad_clip,
                )

            optimizer.step()
            scheduler.step()
            step += 1

            running_loss += losses["loss"].item()
            running_mse += losses["mse"].item()
            running_cos += losses["cosine"].item()

            if main and step % cfg.log_freq == 0:
                avg_loss = running_loss / cfg.log_freq
                avg_mse = running_mse / cfg.log_freq
                avg_cos = running_cos / cfg.log_freq
                lr_now = scheduler.get_last_lr()[0]
                print(
                    f"[step {step:6d}] "
                    f"loss={avg_loss:.4f}  mse={avg_mse:.4f}  cos={avg_cos:.4f}  "
                    f"lr={lr_now:.2e}"
                )
                running_loss = running_mse = running_cos = 0.0

            if main and (step % cfg.save_freq == 0 or step == cfg.steps):
                ckpt_dir = os.path.join(cfg.output_dir, f"step_{step:06d}")
                os.makedirs(ckpt_dir, exist_ok=True)

                if cfg.finetune_mode == "lora":
                    # Save LoRA adapters
                    try:
                        raw_model.language_model.save_pretrained(
                            os.path.join(ckpt_dir, "lora_adapters")
                        )
                    except Exception as e:
                        print(f"  WARNING: could not save LoRA adapters: {e}")
                else:
                    # Save full language model state_dict
                    lm = raw_model._pg.paligemma.model.language_model
                    torch.save(
                        lm.state_dict(),
                        os.path.join(ckpt_dir, "language_model.pt"),
                    )

                # Save projection head
                torch.save(
                    raw_model.proj.state_dict(),
                    os.path.join(ckpt_dir, "proj_head.pt"),
                )

                # Save config for auto-detection at eval time
                with open(os.path.join(ckpt_dir, "train_config.json"), "w") as f:
                    json.dump({"finetune_mode": cfg.finetune_mode}, f)

                print(f"  Saved checkpoint to {ckpt_dir}")

    if main:
        print("Training complete.")
    cleanup_ddp(is_ddp)


# ---------------------------------------------------------------------------
# CLI entry point
# ---------------------------------------------------------------------------

def main() -> None:
    cfg = VLMTrainConfig(
        dataset_root=os.environ.get(
            "DATASET_ROOT",
            "/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero",
        ),
        f_targets_path=os.environ.get(
            "F_TARGETS",
            os.path.join(os.path.dirname(__file__), "f_targets.npz"),
        ),
        output_dir=os.environ.get(
            "OUTPUT_DIR",
            os.path.join(os.path.dirname(__file__), "..", "outputs", "vlm_f"),
        ),
        finetune_mode=os.environ.get("FINETUNE_MODE", "lora"),
    )
    train(cfg)


if __name__ == "__main__":
    main()

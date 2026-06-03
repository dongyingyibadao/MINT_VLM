"""Evaluate VLM f-embedding predictor.

Three evaluation tiers:
  1. Embedding-level: MSE and cosine similarity of predicted f vs ground truth f
  2. Token-level: per-scale token accuracy (quantize pred_f and gt_f, compare indices)
  3. Action-level: decode pred_f to actions, compare with ground truth actions

Usage:
    cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT
    python -m vlm_s1_predictor.evaluate \
        --checkpoint_dir ./outputs/vlm_f/step_030000 \
        --f_targets ./vlm_s1_predictor/f_targets.npz \
        --dataset_root /path/to/libero
"""

import argparse
import copy
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vlm_s1_predictor.config import VLMTrainConfig  # noqa: E402
from vlm_s1_predictor.dataset import build_dataloader  # noqa: E402
from vlm_s1_predictor.model import VLMForFPrediction  # noqa: E402
from vlm_s1_predictor.sdat_utils import (  # noqa: E402
    build_sdat,
    decode_f_to_actions,
    quantize_f_to_indices,
)


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate VLM f-embedding predictor")
    p.add_argument("--checkpoint_dir", required=True, help="Path to checkpoint directory")
    p.add_argument(
        "--f_targets",
        default=os.path.join(os.path.dirname(os.path.abspath(__file__)), "f_targets.npz"),
    )
    p.add_argument(
        "--dataset_root",
        default="/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero",
    )
    p.add_argument("--num_eval_samples", type=int, default=5000)
    p.add_argument("--batch_size", type=int, default=16)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument(
        "--sdat_config",
        default=(
            "/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141"
            "/MINT/MINT-official-tokenize/config.yaml"
        ),
    )
    p.add_argument(
        "--sdat_ckpt",
        default=(
            "/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141"
            "/MINT/MINT-official-tokenize/ms_vqvae.pth"
        ),
    )
    return p.parse_args()


def load_trained_model(cfg: VLMTrainConfig, checkpoint_dir: str, device: torch.device):
    """Load a trained VLMForFPrediction from checkpoint (auto-detects LoRA vs full)."""
    is_lora = os.path.exists(os.path.join(checkpoint_dir, "lora_adapters"))
    is_full = os.path.exists(os.path.join(checkpoint_dir, "language_model.pt"))

    if is_lora:
        from peft import PeftModel

        model = VLMForFPrediction(cfg, init_lora=False)
        lm = model._pg.paligemma.model.language_model
        lm_peft = PeftModel.from_pretrained(
            lm, os.path.join(checkpoint_dir, "lora_adapters")
        )
        model._pg.paligemma.model.language_model = lm_peft
        print(f"  Loaded LoRA checkpoint from {checkpoint_dir}")
    elif is_full:
        cfg_full = copy.copy(cfg)
        cfg_full.finetune_mode = "full"
        model = VLMForFPrediction(cfg_full, init_lora=False)
        lm_sd = torch.load(
            os.path.join(checkpoint_dir, "language_model.pt"), map_location="cpu"
        )
        model._pg.paligemma.model.language_model.load_state_dict(lm_sd)
        print(f"  Loaded full fine-tuned checkpoint from {checkpoint_dir}")
    else:
        raise FileNotFoundError(
            f"No lora_adapters/ or language_model.pt found in {checkpoint_dir}"
        )

    # Load projection head
    proj_sd = torch.load(
        os.path.join(checkpoint_dir, "proj_head.pt"), map_location="cpu"
    )
    model.proj.load_state_dict(proj_sd)

    return model.to(device).eval()


@torch.no_grad()
def evaluate_embedding_level(pred_f: torch.Tensor, gt_f: torch.Tensor) -> dict:
    """Tier 1: MSE and cosine similarity on flattened f vectors."""
    mse = F.mse_loss(pred_f, gt_f).item()
    cos_sim = F.cosine_similarity(pred_f, gt_f, dim=-1).mean().item()
    return {"mse": mse, "cosine_sim": cos_sim}


@torch.no_grad()
def evaluate_token_level(sdat, pred_f: torch.Tensor, gt_f: torch.Tensor) -> dict:
    """Tier 2: Per-scale token accuracy."""
    pred_indices = quantize_f_to_indices(sdat, pred_f)
    gt_indices = quantize_f_to_indices(sdat, gt_f)

    scale_names = ["S1", "S2", "S3"]
    results = {}
    for pred_idx, gt_idx, name in zip(pred_indices, gt_indices, scale_names):
        acc = (pred_idx == gt_idx).float().mean().item()
        results[f"{name}_token_acc"] = acc

    all_pred = torch.cat(pred_indices, dim=1)
    all_gt = torch.cat(gt_indices, dim=1)
    results["all_token_acc"] = (all_pred == all_gt).float().mean().item()
    return results


@torch.no_grad()
def evaluate_action_level(
    sdat, pred_f: torch.Tensor, gt_actions: torch.Tensor
) -> dict:
    """Tier 3: Action reconstruction quality."""
    rec_actions = decode_f_to_actions(sdat, pred_f)

    mse_pos = F.mse_loss(rec_actions[..., :3], gt_actions[..., :3]).item()
    mse_rot = F.mse_loss(rec_actions[..., 3:6], gt_actions[..., 3:6]).item()
    mse_all = F.mse_loss(rec_actions[..., :6], gt_actions[..., :6]).item()

    grip_pred = (rec_actions[..., 6] > 0.5).float()
    grip_gt = (gt_actions[..., 6] > 0.5).float()
    grip_acc = (grip_pred == grip_gt).float().mean().item()

    return {
        "action_mse_pos": mse_pos,
        "action_mse_rot": mse_rot,
        "action_mse_all": mse_all,
        "grip_acc": grip_acc,
    }


def main():
    args = parse_args()
    device = torch.device(args.device)

    print(f"=== VLM f-Embedding Evaluation (Test Split) ===")
    print(f"Checkpoint: {args.checkpoint_dir}")
    print(f"Device: {device}")

    # Load SDAT
    print("Loading SDAT tokenizer...")
    sdat = build_sdat(args.sdat_config, args.sdat_ckpt, device=str(device))

    # Load config
    cfg = VLMTrainConfig(
        dataset_root=args.dataset_root,
        f_targets_path=args.f_targets,
    )

    # Load action_chunks and apply the same test-split mask as the dataset
    print(f"Loading targets from {args.f_targets}...")
    data = np.load(args.f_targets)
    action_chunks_all = data["action_chunks"]  # (248070, 16, 7)
    episode_indices_all = data["episode_indices"]  # (248070,)

    # Reproduce the same split logic as LiberoChunkDataset._apply_split
    unique_eps = np.unique(episode_indices_all)
    rng = np.random.default_rng(cfg.split_seed)
    perm = rng.permutation(unique_eps)
    n_train = int(len(perm) * cfg.train_ratio)
    test_eps = set(perm[n_train:].tolist())
    test_mask = np.isin(episode_indices_all, list(test_eps))
    action_chunks_test = torch.tensor(
        action_chunks_all[test_mask], dtype=torch.float32
    )
    n_test_total = int(test_mask.sum())
    print(f"Test split: {len(test_eps)} episodes, {n_test_total:,} chunks")

    N = min(args.num_eval_samples, n_test_total)
    print(f"Evaluating on first {N} samples")

    # Load model
    print("Loading trained model...")
    model = load_trained_model(cfg, args.checkpoint_dir, device)

    # Load tokenizer
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(cfg.tokenizer_name)
    tokenizer.padding_side = "right"

    # Build dataloader on test split (shuffle=False for sequential alignment)
    dataloader = build_dataloader(
        dataset_root=cfg.dataset_root,
        f_targets_path=cfg.f_targets_path,
        tokenizer=tokenizer,
        batch_size=args.batch_size,
        num_workers=2,
        shuffle=False,
        split="test",
        train_ratio=cfg.train_ratio,
        split_seed=cfg.split_seed,
    )

    # Collect predictions
    print("Running VLM inference...")
    all_pred_f = []
    all_gt_f = []
    n_collected = 0

    with torch.no_grad():
        for batch in dataloader:
            if n_collected >= N:
                break

            frames = batch["frames"].to(device)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            gt_f_batch = batch["f_emb"]

            pred_f = model(frames, input_ids, attention_mask).cpu()
            all_pred_f.append(pred_f)
            all_gt_f.append(gt_f_batch)
            n_collected += len(pred_f)

            if n_collected % (args.batch_size * 10) == 0:
                print(f"  {n_collected}/{N} samples processed")

    all_pred_f = torch.cat(all_pred_f, dim=0)[:N]
    all_gt_f = torch.cat(all_gt_f, dim=0)[:N]
    gt_actions = action_chunks_test[:N]
    print(f"Collected {len(all_pred_f)} predictions")

    # --- Tier 1: Embedding Level ---
    print("\n--- Tier 1: Embedding Level ---")
    emb_results = evaluate_embedding_level(all_pred_f, all_gt_f)
    print(f"  MSE (pred_f vs gt_f):     {emb_results['mse']:.6f}")
    print(f"  Cosine Similarity:         {emb_results['cosine_sim']:.4f}")

    # --- Tier 2: Token Level ---
    print("\n--- Tier 2: Token Level (per-scale accuracy) ---")
    pred_f_dev = all_pred_f.to(device)
    gt_f_dev = all_gt_f.to(device)
    token_results = evaluate_token_level(sdat, pred_f_dev, gt_f_dev)
    print(f"  S1 token acc (1 token):    {token_results['S1_token_acc']:.4f}")
    print(f"  S2 token acc (2 tokens):   {token_results['S2_token_acc']:.4f}")
    print(f"  S3 token acc (4 tokens):   {token_results['S3_token_acc']:.4f}")
    print(f"  All tokens acc (7 total):  {token_results['all_token_acc']:.4f}")

    # --- Tier 3: Action Level ---
    print("\n--- Tier 3: Action Reconstruction ---")
    gt_actions_dev = gt_actions.to(device)
    action_results = evaluate_action_level(sdat, pred_f_dev, gt_actions_dev)
    print(f"  Position MSE:              {action_results['action_mse_pos']:.6f}")
    print(f"  Rotation MSE:              {action_results['action_mse_rot']:.6f}")
    print(f"  All continuous MSE:        {action_results['action_mse_all']:.6f}")
    print(f"  Gripper accuracy:          {action_results['grip_acc']:.4f}")

    # --- Oracle: GT f → decode (upper bound for VLM prediction) ---
    print("\n--- Oracle (GT f → decode → actions) ---")
    oracle_actions = decode_f_to_actions(sdat, gt_f_dev)
    oracle_pos_mse = F.mse_loss(oracle_actions[..., :3], gt_actions_dev[..., :3]).item()
    oracle_rot_mse = F.mse_loss(oracle_actions[..., 3:6], gt_actions_dev[..., 3:6]).item()
    oracle_all_mse = F.mse_loss(oracle_actions[..., :6], gt_actions_dev[..., :6]).item()
    oracle_grip = (
        ((oracle_actions[..., 6] > 0.5).float() == (gt_actions_dev[..., 6] > 0.5).float())
        .float().mean().item()
    )
    print(f"  Position MSE:              {oracle_pos_mse:.6f}")
    print(f"  Rotation MSE:              {oracle_rot_mse:.6f}")
    print(f"  All continuous MSE:        {oracle_all_mse:.6f}")
    print(f"  Gripper accuracy:          {oracle_grip:.4f}")

    # Save results
    oracle_results = {
        "action_mse_pos": oracle_pos_mse,
        "action_mse_rot": oracle_rot_mse,
        "action_mse_all": oracle_all_mse,
        "grip_acc": oracle_grip,
    }
    all_results = {
        "checkpoint": args.checkpoint_dir,
        "num_samples": N,
        "split": "test",
        "n_test_episodes": len(test_eps),
        "n_test_chunks": n_test_total,
        "embedding": emb_results,
        "token": token_results,
        "action": action_results,
        "oracle": oracle_results,
    }
    out_path = os.path.join(args.checkpoint_dir, "eval_results.json")
    with open(out_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults saved to {out_path}")


if __name__ == "__main__":
    main()

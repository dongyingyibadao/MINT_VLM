"""Pre-extract f-embedding targets from the Libero dataset and save to .npz.

Usage:
    cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT
    python -m vlm_s1_predictor.extract_s1_targets \\
        --dataset_root /inspire/hdd/.../libero \\
        --output vlm_s1_predictor/f_targets.npz

The output .npz contains:
    episode_indices  (N,)      int32   — episode index for each chunk
    start_frames     (N,)      int32   — starting frame_index within the episode
    f_embeddings     (N, 128)  float32 — raw encoder output (pre-quantization)
    action_chunks    (N, 16, 7) float32 — action chunks (for action-level evaluation)
"""

import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np
import pyarrow.parquet as pq
import torch

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from vlm_s1_predictor.sdat_utils import build_sdat, extract_f_embedding  # noqa: E402


def parse_args():
    p = argparse.ArgumentParser(description="Extract f-embedding targets from Libero dataset")
    p.add_argument(
        "--dataset_root",
        default="/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero",
    )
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
    p.add_argument(
        "--output",
        default=os.path.join(
            os.path.dirname(os.path.abspath(__file__)), "f_targets.npz"
        ),
    )
    p.add_argument("--chunk_size", type=int, default=16)
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument(
        "--device", default="cuda" if torch.cuda.is_available() else "cpu"
    )
    return p.parse_args()


def load_all_actions(dataset_root: str):
    """Load (episode_index, frame_index, action[7]) from every data parquet."""
    pattern = os.path.join(dataset_root, "data", "chunk-*", "file-*.parquet")
    pq_files = sorted(glob.glob(pattern))
    if not pq_files:
        raise FileNotFoundError(
            f"No parquet files found with pattern: {pattern}"
        )

    print(f"Found {len(pq_files)} parquet file(s) — loading actions...")
    rows = []
    for pf in pq_files:
        tbl = pq.read_table(pf, columns=["episode_index", "frame_index", "action"])
        d = tbl.to_pydict()
        for ep, fi, act in zip(d["episode_index"], d["frame_index"], d["action"]):
            rows.append((int(ep), int(fi), act))

    print(f"Total rows loaded: {len(rows):,}")
    return rows


def build_chunks(rows, chunk_size: int):
    """Slide a fixed-length window (stride=1) over each episode's frames.

    For episodes shorter than chunk_size, creates one padded chunk using
    repeat-last-action padding (same strategy as SDAT/MINT).

    Returns:
        ep_indices    (N,) int32
        start_frames  (N,) int32
        action_chunks (N, chunk_size, 7) float32
        valid_lens    (N,) int32  — number of real frames before padding
    """
    episodes: dict[int, list] = defaultdict(list)
    for ep, fi, act in rows:
        episodes[ep].append((fi, act))

    ep_indices_list = []
    start_frames_list = []
    action_chunks_list = []
    valid_lens_list = []

    for ep_idx in sorted(episodes.keys()):
        frames = sorted(episodes[ep_idx], key=lambda x: x[0])
        n = len(frames)

        if n == 0:
            continue

        if n < chunk_size:
            # Short episode: pad with repeat-last-action
            ep_indices_list.append(ep_idx)
            start_frames_list.append(frames[0][0])
            actions = np.array([f[1] for f in frames], dtype=np.float32)
            pad_len = chunk_size - n
            pad = np.tile(actions[-1:], (pad_len, 1))
            chunk = np.concatenate([actions, pad], axis=0)
            action_chunks_list.append(chunk)
            valid_lens_list.append(n)
        else:
            # Full-length windows (stride=1)
            for start in range(n - chunk_size + 1):
                ep_indices_list.append(ep_idx)
                start_frames_list.append(frames[start][0])
                chunk = np.array(
                    [frames[start + i][1] for i in range(chunk_size)],
                    dtype=np.float32,
                )
                action_chunks_list.append(chunk)
                valid_lens_list.append(chunk_size)

    ep_indices = np.array(ep_indices_list, dtype=np.int32)
    start_frames = np.array(start_frames_list, dtype=np.int32)
    action_chunks = np.stack(action_chunks_list)
    valid_lens = np.array(valid_lens_list, dtype=np.int32)

    n_padded = int((valid_lens < chunk_size).sum())
    print(
        f"Built {len(ep_indices):,} chunks  "
        f"(action_chunks shape: {action_chunks.shape}, "
        f"padded short episodes: {n_padded:,})"
    )
    return ep_indices, start_frames, action_chunks, valid_lens


def main():
    args = parse_args()

    print(f"Loading SDAT on {args.device} ...")
    sdat = build_sdat(args.sdat_config, args.sdat_ckpt, device=args.device)
    f_dim = sdat.Cvae * sdat.patch_nums[-1]
    print(f"SDAT loaded. f_dim={f_dim}, device={args.device}")

    print("Loading action data from parquet files ...")
    rows = load_all_actions(args.dataset_root)
    ep_indices, start_frames, action_chunks, valid_lens = build_chunks(rows, args.chunk_size)
    del rows

    N = len(ep_indices)
    f_embeddings = np.zeros((N, f_dim), dtype=np.float32)

    print(f"Extracting f embeddings in batches of {args.batch_size} ...")
    n_batches = (N + args.batch_size - 1) // args.batch_size
    for batch_i, i in enumerate(range(0, N, args.batch_size)):
        batch_np = action_chunks[i : i + args.batch_size]
        batch_t = torch.tensor(batch_np, device=args.device)
        f_emb = extract_f_embedding(sdat, batch_t)
        f_embeddings[i : i + len(batch_t)] = f_emb.cpu().numpy()

        if (batch_i + 1) % 50 == 0 or (batch_i + 1) == n_batches:
            print(f"  {i + len(batch_t):>7,}/{N:,} chunks processed")

    # Log statistics
    print(f"\nf_embeddings stats: mean={f_embeddings.mean():.4f}, "
          f"std={f_embeddings.std():.4f}, "
          f"min={f_embeddings.min():.4f}, max={f_embeddings.max():.4f}")

    print(f"Saving to: {args.output}")
    os.makedirs(os.path.dirname(os.path.abspath(args.output)), exist_ok=True)
    np.savez(
        args.output,
        episode_indices=ep_indices,
        start_frames=start_frames,
        f_embeddings=f_embeddings,
        action_chunks=action_chunks,
        valid_lens=valid_lens,
    )
    print(
        f"Saved {N:,} entries:\n"
        f"  episode_indices : {ep_indices.shape}  dtype={ep_indices.dtype}\n"
        f"  start_frames    : {start_frames.shape}  dtype={start_frames.dtype}\n"
        f"  f_embeddings    : {f_embeddings.shape}  dtype={f_embeddings.dtype}\n"
        f"  action_chunks   : {action_chunks.shape}  dtype={action_chunks.dtype}\n"
        f"  valid_lens      : {valid_lens.shape}  dtype={valid_lens.dtype}\n"
        f"  padded chunks   : {int((valid_lens < args.chunk_size).sum()):,}\n"
        f"  file size       : ~{(f_embeddings.nbytes + action_chunks.nbytes) / 1e6:.1f} MB"
    )


if __name__ == "__main__":
    main()

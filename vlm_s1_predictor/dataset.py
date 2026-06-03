"""PyTorch Dataset for VLM f-embedding prediction training on Libero.

Each sample provides:
  - frames:         (N_vis, 3, H, W) float32 in [-1, 1]   — uniformly sampled frames
  - input_ids:      (max_text_len,) int64                  — tokenised task text
  - attention_mask: (max_text_len,) bool                   — valid token mask
  - f_emb:          (f_dim,) float32                       — pre-extracted encoder output
"""

import glob
import io
import json
import os
from collections import OrderedDict
from typing import Dict, Optional, Tuple

import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch.utils.data import Dataset


class LiberoChunkDataset(Dataset):
    """Libero action-chunk dataset with pre-extracted f-embedding targets.

    Data path layout expected (from info.json):
        <dataset_root>/data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet
        <dataset_root>/meta/tasks.parquet      — task_index → task_description
        <dataset_root>/meta/episodes.parquet   — episode metadata
    """

    def __init__(
        self,
        dataset_root: str,
        f_targets_path: str,
        tokenizer,
        chunk_size: int = 16,
        n_vis_frames: int = 4,
        image_size: int = 224,
        max_text_len: int = 64,
        parquet_cache_size: int = 32,
        split: str = "all",
        train_ratio: float = 0.8,
        split_seed: int = 42,
    ):
        """
        Args:
            dataset_root:        Root directory of the Libero dataset.
            f_targets_path:      Path to .npz produced by extract_s1_targets.py.
            tokenizer:           HuggingFace tokenizer (PaliGemma tokenizer).
            chunk_size:          Action chunk length (default 16).
            n_vis_frames:        Number of uniformly sampled frames per chunk.
            image_size:          Target image resolution (H = W).
            max_text_len:        Maximum tokenised text length.
            parquet_cache_size:  Number of parquet files to keep in memory.
            split:               "train", "test", or "all" (no filtering).
            train_ratio:         Fraction of episodes for training (default 0.8).
            split_seed:          Seed for deterministic episode split (default 42).
        """
        self.dataset_root = dataset_root
        self.tokenizer = tokenizer
        self.chunk_size = chunk_size
        self.n_vis_frames = n_vis_frames
        self.image_size = image_size
        self.max_text_len = max_text_len

        # Uniform frame offsets within a chunk: e.g. [0, 5, 10, 15] for T=16, N=4
        self.frame_offsets = np.linspace(0, chunk_size - 1, n_vis_frames, dtype=int)

        # ------------------------------------------------------------------
        # Load pre-extracted f-embedding targets
        # ------------------------------------------------------------------
        data = np.load(f_targets_path)
        assert "f_embeddings" in data, (
            f"Expected key 'f_embeddings' in {f_targets_path}. "
            f"Found keys: {list(data.keys())}. Re-run extract_s1_targets.py."
        )
        self.episode_indices: np.ndarray = data["episode_indices"]  # (N,) int32
        self.start_frames: np.ndarray = data["start_frames"]        # (N,) int32
        self.f_embeddings: np.ndarray = data["f_embeddings"]        # (N, 128) float32
        self.valid_lens: np.ndarray = data.get("valid_lens", np.full(len(self.episode_indices), chunk_size, dtype=np.int32))

        # Apply episode-level train/test split
        if split in ("train", "test"):
            self._apply_split(split, train_ratio, split_seed)

        self._N = len(self.episode_indices)

        # ------------------------------------------------------------------
        # Load episode metadata from meta/episodes.parquet
        #   episode_meta[ep_idx] = (chunk_index, file_index, task_str)
        # ------------------------------------------------------------------
        self.episode_meta: Dict[int, Tuple[int, int, str]] = (
            self._load_episode_meta()
        )

        # ------------------------------------------------------------------
        # Simple LRU cache for parquet files
        #   _parquet_cache[(chunk_idx, file_idx)] ->
        #       {ep_idx: {frame_idx: img_bytes}}
        # ------------------------------------------------------------------
        self._parquet_cache: OrderedDict = OrderedDict()
        self._parquet_cache_size = parquet_cache_size

    # ------------------------------------------------------------------
    # Episode-level train/test split
    # ------------------------------------------------------------------

    def _apply_split(self, split: str, train_ratio: float, split_seed: int):
        """Filter chunks to keep only those belonging to train or test episodes."""
        unique_eps = np.unique(self.episode_indices)
        rng = np.random.default_rng(split_seed)
        perm = rng.permutation(unique_eps)
        n_train = int(len(perm) * train_ratio)

        if split == "train":
            keep_eps = set(perm[:n_train].tolist())
        else:
            keep_eps = set(perm[n_train:].tolist())

        mask = np.isin(self.episode_indices, list(keep_eps))
        self.episode_indices = self.episode_indices[mask]
        self.start_frames = self.start_frames[mask]
        self.f_embeddings = self.f_embeddings[mask]
        self.valid_lens = self.valid_lens[mask]

    # ------------------------------------------------------------------
    # Metadata helpers
    # ------------------------------------------------------------------

    def _load_episode_meta(self) -> Dict[int, Tuple[int, int, str]]:
        """Load episode → (chunk_index, file_index, task_str) mapping.

        Builds the mapping by scanning data parquet files for episode indices
        (only reads the episode_index column, fast), and loads task strings
        from the meta/episodes directory.
        """
        # --- Task descriptions from meta/episodes ---
        eps_path = os.path.join(self.dataset_root, "meta", "episodes")
        if os.path.isdir(eps_path):
            tbl = pq.read_table(eps_path, columns=["episode_index", "tasks"])
        else:
            tbl = pq.read_table(eps_path + ".parquet", columns=["episode_index", "tasks"])
        d = tbl.to_pydict()
        ep_to_task: Dict[int, str] = {}
        for ep_i, tasks in zip(d["episode_index"], d["tasks"]):
            ep_to_task[int(ep_i)] = tasks[0] if tasks else ""

        # --- Build correct episode → (chunk_idx, file_idx) by scanning data files ---
        pattern = os.path.join(self.dataset_root, "data", "chunk-*", "file-*.parquet")
        pq_files = sorted(glob.glob(pattern))

        ep_to_file: Dict[int, Tuple[int, int]] = {}
        for pf in pq_files:
            parts = pf.split(os.sep)
            chunk_str = [p for p in parts if p.startswith("chunk-")][-1]
            file_str = [p for p in parts if p.startswith("file-")][-1]
            chunk_idx = int(chunk_str.split("-")[1])
            file_idx = int(file_str.split("-")[1].split(".")[0])

            ep_col = pq.read_table(pf, columns=["episode_index"]).to_pydict()["episode_index"]
            for ep_i in set(ep_col):
                ep_to_file[int(ep_i)] = (chunk_idx, file_idx)

        # --- Combine ---
        meta: Dict[int, Tuple[int, int, str]] = {}
        for ep_idx, (chunk_idx, file_idx) in ep_to_file.items():
            task_str = ep_to_task.get(ep_idx, "")
            meta[ep_idx] = (chunk_idx, file_idx, task_str)
        return meta

    # ------------------------------------------------------------------
    # Parquet loading with LRU cache
    # ------------------------------------------------------------------

    def _load_parquet(
        self, chunk_idx: int, file_idx: int
    ) -> Dict[int, Dict[int, bytes]]:
        """Load a parquet file and index it as {ep_idx: {frame_idx: img_bytes}}.

        Returns:
            Nested dict for fast lookup: episode_index → frame_index → JPEG bytes.
        """
        key = (chunk_idx, file_idx)
        if key in self._parquet_cache:
            self._parquet_cache.move_to_end(key)
            return self._parquet_cache[key]

        path = os.path.join(
            self.dataset_root,
            "data",
            f"chunk-{chunk_idx:03d}",
            f"file-{file_idx:03d}.parquet",
        )
        tbl = pq.read_table(
            path,
            columns=["episode_index", "frame_index", "observation.images.image"],
        )
        d = tbl.to_pydict()

        # Build two-level lookup
        frame_data: Dict[int, Dict[int, bytes]] = {}
        for ep_i, fi, img_dict in zip(
            d["episode_index"], d["frame_index"], d["observation.images.image"]
        ):
            ep_i = int(ep_i)
            fi = int(fi)
            img_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
            if ep_i not in frame_data:
                frame_data[ep_i] = {}
            frame_data[ep_i][fi] = img_bytes

        # Evict oldest entry if cache is full
        if len(self._parquet_cache) >= self._parquet_cache_size:
            self._parquet_cache.popitem(last=False)
        self._parquet_cache[key] = frame_data
        return frame_data

    # ------------------------------------------------------------------
    # Image decoding
    # ------------------------------------------------------------------

    def _decode_image(self, img_bytes: bytes) -> torch.Tensor:
        """JPEG bytes → (3, H, W) float32 tensor in [-1, 1]."""
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0 * 2.0 - 1.0  # [-1, 1]
        return torch.from_numpy(arr.transpose(2, 0, 1))  # (3, H, W)

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return self._N

    def __getitem__(self, idx: int) -> dict:
        ep_idx = int(self.episode_indices[idx])
        start_frame = int(self.start_frames[idx])
        valid_len = int(self.valid_lens[idx])
        f_emb = torch.from_numpy(self.f_embeddings[idx].copy())  # (f_dim,)

        # Look up which parquet file holds this episode
        chunk_idx, file_idx, task_str = self.episode_meta[ep_idx]

        # Load (possibly cached) parquet, get {frame_idx: img_bytes} for this episode
        frame_data = self._load_parquet(chunk_idx, file_idx)
        ep_frames = frame_data[ep_idx]  # {frame_idx: bytes}

        # Uniformly sample n_vis_frames from the chunk window
        # For padded chunks (valid_len < chunk_size), clamp indices to valid range
        # and repeat the last valid frame for any index beyond valid_len
        sampled_offsets = np.linspace(0, self.chunk_size - 1, self.n_vis_frames, dtype=int)
        frame_tensors = []
        last_valid_frame_idx = start_frame + valid_len - 1
        for off in sampled_offsets:
            fi = start_frame + int(off)
            if fi > last_valid_frame_idx:
                fi = last_valid_frame_idx  # repeat last valid frame
            frame_tensors.append(self._decode_image(ep_frames[fi]))
        frames = torch.stack(frame_tensors)
        # frames: (N_vis, 3, H, W)

        # Tokenise task description
        text = f"Task: {task_str.strip().replace('_', ' ')};\nAction: "
        enc = self.tokenizer(
            text,
            return_tensors="pt",
            max_length=self.max_text_len,
            padding="max_length",
            truncation=True,
        )
        input_ids = enc.input_ids.squeeze(0)             # (max_text_len,)
        attention_mask = enc.attention_mask.squeeze(0).bool()  # (max_text_len,)

        return {
            "frames": frames,            # (N_vis, 3, H, W)  float32
            "input_ids": input_ids,      # (max_text_len,)   int64
            "attention_mask": attention_mask,  # (max_text_len,) bool
            "f_emb": f_emb,              # (f_dim,)          float32
        }


def build_dataloader(
    dataset_root: str,
    f_targets_path: str,
    tokenizer,
    batch_size: int = 16,
    num_workers: int = 4,
    chunk_size: int = 16,
    n_vis_frames: int = 4,
    image_size: int = 224,
    max_text_len: int = 64,
    shuffle: bool = True,
    parquet_cache_size: int = 32,
    split: str = "all",
    train_ratio: float = 0.8,
    split_seed: int = 42,
) -> torch.utils.data.DataLoader:
    """Convenience factory that returns a ready-to-use DataLoader."""
    dataset = LiberoChunkDataset(
        dataset_root=dataset_root,
        f_targets_path=f_targets_path,
        tokenizer=tokenizer,
        chunk_size=chunk_size,
        n_vis_frames=n_vis_frames,
        image_size=image_size,
        max_text_len=max_text_len,
        parquet_cache_size=parquet_cache_size,
        split=split,
        train_ratio=train_ratio,
        split_seed=split_seed,
    )
    return torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=True,
        persistent_workers=(num_workers > 0),
        drop_last=True,
    )

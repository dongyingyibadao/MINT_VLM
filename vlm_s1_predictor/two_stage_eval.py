"""Two-Stage Evaluation: VLM S1 injection into lerobot-eval framework.

Uses the official lerobot-eval pipeline (env wrapper, preprocessor, action queue,
IntentionEnsembler) unchanged. Only wraps MINTPolicy to inject VLM-predicted S1
tokens at inference time.

VLM input frames come from the GT dataset trajectory (oracle frames), matching
the training distribution exactly: 4 frames at offsets [0, 5, 10, 15] within
each 16-step chunk.

Usage:
    cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

    # Two-stage eval (VLM S1 + GT frames)
    python -m vlm_s1_predictor.two_stage_eval \
        --policy.path=huangrm/MINT-libero \
        --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
        --env.type=libero \
        --env.task=libero_10 \
        --eval.n_episodes=2 \
        --eval.batch_size=1 \
        --policy.n_action_steps=4 \
        --vlm_checkpoint=./outputs/vlm_f_lora/step_020000 \
        --seed=42

    # Baseline (no S1 injection, should match lerobot-eval)
    python -m vlm_s1_predictor.two_stage_eval \
        --policy.path=huangrm/MINT-libero \
        --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
        --env.type=libero \
        --env.task=libero_10 \
        --eval.n_episodes=2 \
        --eval.batch_size=1 \
        --policy.n_action_steps=4 \
        --baseline \
        --seed=42
"""

import io
import json
import logging
import os
import sys
from collections import OrderedDict
from contextlib import nullcontext
from pathlib import Path

import glob
import numpy as np
import pyarrow.parquet as pq
import torch
from PIL import Image
from torch import Tensor
from transformers import AutoTokenizer

# ---------------------------------------------------------------------------
# Ensure the MINT project root is importable
# ---------------------------------------------------------------------------
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

_MINT_SRC = os.path.join(_REPO_ROOT, "lerobot_policy_mint", "src")
if _MINT_SRC not in sys.path:
    sys.path.insert(0, _MINT_SRC)

from vlm_s1_predictor.config import VLMTrainConfig
from vlm_s1_predictor.evaluate import load_trained_model
from vlm_s1_predictor.sdat_utils import build_sdat, quantize_f_to_indices

from lerobot_policy_mint.modeling_mint import MINTPolicy


# ===========================================================================
# GTFrameProvider: load GT frames from the LIBERO HuggingFace dataset
# ===========================================================================

class GTFrameProvider:
    """Provides GT future frames from the LIBERO dataset for VLM inference.

    Given (episode_idx, env_step), returns 4 frames at offsets [0, 5, 10, 15]
    from the chunk start, matching VLM training distribution.
    """

    def __init__(
        self,
        dataset_root: str,
        n_vis_frames: int = 4,
        chunk_size: int = 16,
        image_size: int = 224,
        parquet_cache_size: int = 32,
    ):
        self.dataset_root = dataset_root
        self.n_vis_frames = n_vis_frames
        self.chunk_size = chunk_size
        self.image_size = image_size
        self.frame_offsets = np.linspace(0, chunk_size - 1, n_vis_frames, dtype=int)

        self._parquet_cache: OrderedDict = OrderedDict()
        self._parquet_cache_size = parquet_cache_size

        print("[GTFrameProvider] Building episode metadata...")
        self.episode_meta = self._build_episode_meta()
        self.task_episodes = self._build_task_episodes()
        print(f"[GTFrameProvider] {len(self.episode_meta)} episodes, "
              f"{len(self.task_episodes)} tasks")

    def _build_episode_meta(self):
        """Build episode_idx → (chunk_idx, file_idx, task_str, n_frames)."""
        eps_path = os.path.join(self.dataset_root, "meta", "episodes")
        if os.path.isdir(eps_path):
            tbl = pq.read_table(eps_path, columns=["episode_index", "tasks", "length"])
        else:
            tbl = pq.read_table(eps_path + ".parquet", columns=["episode_index", "tasks", "length"])
        d = tbl.to_pydict()

        ep_info = {}
        for ep_i, tasks, length in zip(d["episode_index"], d["tasks"], d["length"]):
            ep_i = int(ep_i)
            task_str = tasks[0] if tasks else ""
            ep_info[ep_i] = {"task": task_str, "length": int(length)}

        pattern = os.path.join(self.dataset_root, "data", "chunk-*", "file-*.parquet")
        pq_files = sorted(glob.glob(pattern))

        meta = {}
        for pf in pq_files:
            parts = pf.split(os.sep)
            chunk_str = [p for p in parts if p.startswith("chunk-")][-1]
            file_str = [p for p in parts if p.startswith("file-")][-1]
            chunk_idx = int(chunk_str.split("-")[1])
            file_idx = int(file_str.split("-")[1].split(".")[0])

            ep_col = pq.read_table(pf, columns=["episode_index"]).to_pydict()["episode_index"]
            for ep_i in set(ep_col):
                ep_i = int(ep_i)
                info = ep_info.get(ep_i, {"task": "", "length": 0})
                meta[ep_i] = (chunk_idx, file_idx, info["task"], info["length"])

        return meta

    def _build_task_episodes(self):
        """Build task_str → sorted list of episode indices."""
        task_eps = {}
        for ep_idx, (_, _, task_str, _) in self.episode_meta.items():
            if task_str not in task_eps:
                task_eps[task_str] = []
            task_eps[task_str].append(ep_idx)
        for k in task_eps:
            task_eps[k].sort()
        return task_eps

    def get_episode_for_task(self, task_name: str, episode_within_task: int) -> int:
        """Map (task_name, episode_index_within_task) → global episode_index."""
        eps = self.task_episodes.get(task_name, [])
        if not eps:
            raise ValueError(f"No episodes found for task '{task_name}'")
        idx = episode_within_task % len(eps)
        return eps[idx]

    def get_frames(self, episode_idx: int, env_step: int) -> torch.Tensor:
        """Get 4 GT frames for VLM input at the given env step.

        Returns: (4, 3, 224, 224) float32 tensor in [-1, 1]
        """
        chunk_idx, file_idx, _, n_frames = self.episode_meta[episode_idx]
        last_valid_frame = n_frames - 1

        frame_data = self._load_parquet(chunk_idx, file_idx)
        ep_frames = frame_data.get(episode_idx, {})

        frame_tensors = []
        for off in self.frame_offsets:
            fi = min(env_step + int(off), last_valid_frame)
            if fi in ep_frames:
                frame_tensors.append(self._decode_image(ep_frames[fi]))
            else:
                frame_tensors.append(torch.zeros(3, self.image_size, self.image_size))

        return torch.stack(frame_tensors)  # (4, 3, 224, 224)

    def _load_parquet(self, chunk_idx: int, file_idx: int):
        """Load parquet with LRU cache."""
        key = (chunk_idx, file_idx)
        if key in self._parquet_cache:
            self._parquet_cache.move_to_end(key)
            return self._parquet_cache[key]

        path = os.path.join(
            self.dataset_root, "data",
            f"chunk-{chunk_idx:03d}", f"file-{file_idx:03d}.parquet",
        )
        tbl = pq.read_table(
            path, columns=["episode_index", "frame_index", "observation.images.image"],
        )
        d = tbl.to_pydict()

        frame_data = {}
        for ep_i, fi, img_dict in zip(
            d["episode_index"], d["frame_index"], d["observation.images.image"]
        ):
            ep_i, fi = int(ep_i), int(fi)
            img_bytes = img_dict["bytes"] if isinstance(img_dict, dict) else img_dict
            if ep_i not in frame_data:
                frame_data[ep_i] = {}
            frame_data[ep_i][fi] = img_bytes

        if len(self._parquet_cache) >= self._parquet_cache_size:
            self._parquet_cache.popitem(last=False)
        self._parquet_cache[key] = frame_data
        return frame_data

    def _decode_image(self, img_bytes: bytes) -> torch.Tensor:
        """JPEG bytes → (3, H, W) float32 in [-1, 1]."""
        img = Image.open(io.BytesIO(img_bytes)).convert("RGB")
        if img.size != (self.image_size, self.image_size):
            img = img.resize((self.image_size, self.image_size), Image.BILINEAR)
        arr = np.array(img, dtype=np.float32) / 255.0 * 2.0 - 1.0
        return torch.from_numpy(arr.transpose(2, 0, 1))


# ===========================================================================
# TwoStagePolicy: wraps MINTPolicy, injects VLM S1 at inference time
# ===========================================================================

class TwoStagePolicy(MINTPolicy):
    """MINTPolicy subclass that injects VLM-predicted S1 tokens.

    Inherits from MINTPolicy so lerobot-eval treats it as a valid policy.
    Overrides select_action() to inject S1 when the action queue is empty.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._vlm_model = None
        self._vlm_tokenizer = None
        self._sdat = None
        self._gt_provider = None
        self._current_episode_idx = None
        self._env_step = 0
        self._task_text = ""
        self._baseline_mode = True

    def setup_vlm(self, vlm_model, vlm_tokenizer, sdat, gt_provider: GTFrameProvider):
        """Configure VLM components after policy construction."""
        self._vlm_model = vlm_model
        self._vlm_tokenizer = vlm_tokenizer
        self._sdat = sdat
        self._gt_provider = gt_provider
        self._baseline_mode = False

    def set_episode_context(self, episode_idx: int, task_text: str):
        """Set current GT episode for frame retrieval."""
        self._current_episode_idx = episode_idx
        self._task_text = task_text
        self._env_step = 0

    def reset(self):
        """Reset action queue and step counter."""
        super().reset()
        self._env_step = 0
        self._current_episode_idx = None

    @torch.no_grad()
    def select_action(self, batch: dict[str, Tensor], inject_s1_idx=None) -> Tensor:
        """Override: inject VLM S1 when action queue is empty."""
        self.eval()

        # Try to set episode context from batch task on first call
        if not self._baseline_mode and self._current_episode_idx is None:
            self._try_set_context_from_batch(batch)

        if len(self._action_queue) == 0:
            s1_idx = None
            if not self._baseline_mode and self._current_episode_idx is not None:
                s1_idx = self._predict_s1()

            actions, intentions = self.predict_action_chunk(batch, inject_s1_idx=s1_idx)
            if intentions is not None:
                self.ensembler.add_chunk(actions, intentions)
            else:
                self.ensembler.add_chunk(actions)
            ensembled_actions = self.ensembler.get_ensembled_actions()
            self._action_queue.extend(ensembled_actions.transpose(0, 1))

        self._env_step += 1
        return self._action_queue.popleft()

    def _try_set_context_from_batch(self, batch):
        """Extract task text from batch and set episode context."""
        task_key = "task"
        if task_key in batch:
            task_text = batch[task_key]
            if isinstance(task_text, (list, tuple)):
                task_text = task_text[0]
            if task_text and self._gt_provider:
                try:
                    ep_idx = self._gt_provider.get_episode_for_task(task_text, 0)
                    self.set_episode_context(ep_idx, task_text)
                except ValueError:
                    pass

    def _predict_s1(self) -> torch.Tensor:
        """Use VLM to predict S1 from GT frames at current env_step."""
        frames = self._gt_provider.get_frames(
            self._current_episode_idx, self._env_step
        )
        frames = frames.unsqueeze(0).to(self.device)  # (1, 4, 3, 224, 224)

        text = f"Task: {self._task_text.strip().replace('_', ' ')};\nAction: "
        enc = self._vlm_tokenizer(
            text,
            return_tensors="pt",
            max_length=64,
            padding="max_length",
            truncation=True,
        )
        input_ids = enc.input_ids.to(self.device)
        attention_mask = enc.attention_mask.bool().to(self.device)

        pred_f = self._vlm_model(frames, input_ids, attention_mask)  # (1, 128)
        s1_indices = quantize_f_to_indices(self._sdat, pred_f)[0]  # (1, 1)
        return s1_indices


# ===========================================================================
# Main entry point
# ===========================================================================

def main():
    from lerobot.configs import parser
    from lerobot.configs.eval import EvalPipelineConfig
    from lerobot.utils.utils import get_safe_torch_device
    from lerobot.utils.random_utils import set_seed

    # --- Extract our custom args from sys.argv before lerobot parses ---
    vlm_checkpoint = None
    baseline = False
    sdat_config = os.path.join(_REPO_ROOT, "MINT-official-tokenize", "config.yaml")
    sdat_ckpt = os.path.join(_REPO_ROOT, "MINT-official-tokenize", "ms_vqvae.pth")
    dataset_root = "/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero"

    filtered_argv = [sys.argv[0]]
    i = 1
    while i < len(sys.argv):
        arg = sys.argv[i]
        if arg == "--vlm_checkpoint" and i + 1 < len(sys.argv):
            vlm_checkpoint = sys.argv[i + 1]
            i += 2
        elif arg.startswith("--vlm_checkpoint="):
            vlm_checkpoint = arg.split("=", 1)[1]
            i += 1
        elif arg == "--baseline":
            baseline = True
            i += 1
        elif arg == "--sdat_config" and i + 1 < len(sys.argv):
            sdat_config = sys.argv[i + 1]
            i += 2
        elif arg.startswith("--sdat_config="):
            sdat_config = arg.split("=", 1)[1]
            i += 1
        elif arg == "--sdat_ckpt" and i + 1 < len(sys.argv):
            sdat_ckpt = sys.argv[i + 1]
            i += 2
        elif arg.startswith("--sdat_ckpt="):
            sdat_ckpt = arg.split("=", 1)[1]
            i += 1
        elif arg == "--dataset_root" and i + 1 < len(sys.argv):
            dataset_root = sys.argv[i + 1]
            i += 2
        elif arg.startswith("--dataset_root="):
            dataset_root = arg.split("=", 1)[1]
            i += 1
        else:
            filtered_argv.append(arg)
            i += 1

    # Replace sys.argv so lerobot's parser.wrap() sees only standard args
    sys.argv = filtered_argv

    @parser.wrap()
    def _run_eval(cfg: EvalPipelineConfig):
        device = get_safe_torch_device(cfg.policy.device, log=True)
        torch.backends.cudnn.benchmark = True
        torch.backends.cuda.matmul.allow_tf32 = True
        set_seed(cfg.seed)

        # --- Load TwoStagePolicy ---
        print(f"[TwoStage] Loading policy from {cfg.policy.pretrained_path}...")
        policy = TwoStagePolicy.from_pretrained(cfg.policy.pretrained_path)
        policy = policy.to(device)
        policy.eval()

        # --- Setup VLM if not baseline ---
        if not baseline and vlm_checkpoint:
            print(f"[TwoStage] Loading VLM from {vlm_checkpoint}...")
            vlm_cfg = VLMTrainConfig()
            vlm_model = load_trained_model(vlm_cfg, vlm_checkpoint, device)

            vlm_tokenizer = AutoTokenizer.from_pretrained(vlm_cfg.tokenizer_name)
            vlm_tokenizer.padding_side = "right"

            print(f"[TwoStage] Loading SDAT tokenizer...")
            sdat = build_sdat(sdat_config, sdat_ckpt, device=str(device))

            print(f"[TwoStage] Loading GT frame provider...")
            gt_provider = GTFrameProvider(dataset_root=dataset_root)

            policy.setup_vlm(vlm_model, vlm_tokenizer, sdat, gt_provider)
            mode_str = f"two-stage (VLM: {vlm_checkpoint})"
        else:
            mode_str = "baseline (no S1 injection)"

        print(f"[TwoStage] Mode: {mode_str}")
        print()

        # --- Create environments ---
        from lerobot.envs.factory import make_env, make_env_pre_post_processors
        from lerobot.policies.factory import make_pre_post_processors
        from lerobot.scripts.lerobot_eval import (
            eval_policy_all,
            close_envs,
        )

        envs = make_env(
            cfg.env,
            n_envs=cfg.eval.batch_size,
        )

        preprocessor_overrides = {
            "device_processor": {"device": str(policy.config.device)},
            "rename_observations_processor": {"rename_map": cfg.rename_map},
        }
        preprocessor, postprocessor = make_pre_post_processors(
            policy_cfg=cfg.policy,
            pretrained_path=cfg.policy.pretrained_path,
            preprocessor_overrides=preprocessor_overrides,
        )
        env_preprocessor, env_postprocessor = make_env_pre_post_processors(
            env_cfg=cfg.env, policy_cfg=cfg.policy
        )

        # --- Run evaluation ---
        output_dir = Path(cfg.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        with torch.no_grad(), torch.autocast(device_type=device.type) if cfg.policy.use_amp else nullcontext():
            info = eval_policy_all(
                envs=envs,
                policy=policy,
                env_preprocessor=env_preprocessor,
                env_postprocessor=env_postprocessor,
                preprocessor=preprocessor,
                postprocessor=postprocessor,
                n_episodes=cfg.eval.n_episodes,
                max_episodes_rendered=10,
                videos_dir=output_dir / "videos",
                start_seed=cfg.seed,
                max_parallel_tasks=cfg.env.max_parallel_tasks,
            )

        # --- Print results ---
        print("\n" + "=" * 60)
        print(f"TWO-STAGE EVALUATION ({mode_str})")
        print("=" * 60)
        if "overall" in info:
            print(f"Overall: {info['overall']}")

        close_envs(envs)

        with open(output_dir / "two_stage_eval_info.json", "w") as f:
            json.dump(info, f, indent=2)
        print(f"\nResults saved to {output_dir / 'two_stage_eval_info.json'}")

    _run_eval()


if __name__ == "__main__":
    main()

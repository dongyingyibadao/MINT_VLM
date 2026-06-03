<div align="center">
  <h1><img src="docs/static/images/favicon.png" style="height:40px;vertical-align:middle;margin-right:10px;">Mimic Intent, Not Just Trajectories</h1>
  <p><strong>An intent-to-execution policy for precise and transferable robotic manipulation.</strong></p>

  <p>
    <a href="https://arxiv.org/abs/2602.08602"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-2602.08602-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white"></a>
    <a href="https://huggingface.co/huangrm/MINT-libero"><img alt="Hugging Face Policy" src="https://img.shields.io/badge/HuggingFace-Policy-ffca28?style=for-the-badge&logo=huggingface&logoColor=black"></a>
    <a href="https://huggingface.co/huangrm/MINT-tokenizer-libero"><img alt="Hugging Face Tokenizer" src="https://img.shields.io/badge/HuggingFace-Tokenizer-ffca28?style=for-the-badge&logo=huggingface&logoColor=black"></a>
  </p>

  <p>
    <img alt="Python" src="https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white" />
    <img alt="Status" src="https://img.shields.io/badge/Status-In%20Progress-f59e0b?style=for-the-badge" />
    <img alt="License" src="https://img.shields.io/badge/License-MIT-16a34a?style=for-the-badge" />
  </p>
</div>

<div align="center">
  <img src="docs/static/images/teaser.png" width="92%" alt="MINT Teaser"/>
  <p style="text-align:left;"><em>SDAT maps each action chunk into multi-scale tokens: coarse tokens capture <strong>intent</strong>, and fine tokens capture <strong>execution details</strong>. The S1 token space forms behavior-level clusters.</em></p>
  <img src="docs/static/images/overview.jpg" width="92%" alt="MINT Overview"/>
  <p style="text-align:left;"><em>MINT predicts tokens from intent to execution with next-scale autoregression, then decodes them into actions. Intent-based ensemble improves long-horizon stability.</em></p>
</div>

---

## Overview ✨

We introduce MINT (Mimic Intent, Not just Trajectories), a framework for end-to-end imitation learning in dexterous manipulation. MINT explicitly <span style="background-color:#e0f2fe;color:#075985;padding:0 4px;border-radius:4px;"><strong>disentangles behavior intent from execution details</strong></span> by learning a hierarchical, multi-scale token representation of actions. Coarse tokens capture global, low-frequency intent, while finer tokens encode high-frequency execution details. Our policy generates trajectories via <span style="background-color:#e0f2fe;color:#075985;padding:0 4px;border-radius:4px;"><strong>next-scale autoregression</strong></span>, performing progressive <span style="background-color:#e0f2fe;color:#075985;padding:0 4px;border-radius:4px;"><strong>intent-to-execution reasoning</strong></span>. This structure enables efficient learning, robust adaptation to environmental dynamics, and <span style="background-color:#e0f2fe;color:#075985;padding:0 4px;border-radius:4px;"><strong>one-shot skill transfer</strong></span> by reusing the intent token from a demonstration. Experiments on simulation and real robots demonstrate strong performance, high generalization, and effective skill transfer.

## Open-Source Roadmap 🗺️

| Track | Scope | Status | Target |
|---|---|---|---|
| ✅ LeRobot Integration | MINT-4B training/evaluation pipeline | Released | Done |
| ✅ Public Weights | LIBERO policy + tokenizer on Hugging Face | Released | Done |
| ✅ SDAT Training | Training scripts + configs | Released | Done |
| 🚧 Lightweight MINT-30M | A lightweight framework | In progress | 2026 H2 |
| 🗓 Multi-dataset Checkpoints | CALVIN / MetaWorld / Bridge policy-tokenizer pairs | Planned | 2026 H2 |
| 🗓 Support Bimanual Manipulation | RoboTwin and other bimanual manipulation benchmarks | Planned | 2026 H3 |

## Installation 🛠️

```bash
conda create -y -n mint python=3.12
conda activate mint

pip install lerobot==0.4.3
# Install LIBERO dependencies via LeRobot:
pip install "lerobot[libero]==0.4.3"

conda install -y ffmpeg -c conda-forge
```

```bash
cd lerobot_policy_mint
pip install -e .
```

Note: If you encounter build errors on Linux, you may also need system packages such as cmake,
build-essential, python3-dev, pkg-config, and FFmpeg development libraries.

```bash
apt-get install cmake build-essential python3-dev pkg-config libavformat-dev libavcodec-dev libavdevice-dev libavutil-dev libswscale-dev libswresample-dev libavfilter-dev
```

## Model Zoo 🧩

### MINT-4B (Lerobot implementation) 🤗
| Dataset | Policy | Tokenizer | Status | Notes |
|---|---|---|---|---|
| LIBERO | [huangrm/MINT-libero](https://huggingface.co/huangrm/MINT-libero) | [huangrm/MINT-tokenizer-libero](https://huggingface.co/huangrm/MINT-tokenizer-libero) | Available | Current public release |
| CALVIN | Coming soon | Coming soon | Planned | Upcoming release |
| MetaWorld | Coming soon | Coming soon | Planned | Upcoming release |
| Bridge | Coming soon | Coming soon | Planned | Upcoming release |

### MINT-30M (A lightweight implementation) ⚡

| Dataset | Policy | Tokenizer | Status | Notes |
|---|---|---|---|---|
| LIBERO | Coming soon | Coming soon | In progress | Upcoming release |
| CALVIN | Coming soon | Coming soon | Planned | Upcoming release |



## Training Example 🏋️

First, download the required tokenizer:

```bash
hf download huangrm/MINT-tokenizer-libero --local-dir <path/to/tokenizer>
```
Or, train your own tokenizer:
```bash
# install tokenizer training dependencies
pip install -r requirements.txt
python -m SDAT.train --config-name train
```

Start training:

```bash
lerobot-train \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --dataset.root=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
    --policy.type=mint \
    --output_dir=./outputs/mint_training \
    --job_name=mint_training \
    --policy.repo_id=mint \
    --policy.pretrained_path=huangrm/pi05_base \
    --policy.vqvae_name_or_path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/sdat/standard/baseline_04_22/2026-04-22-10-43-36/vae-ckpt-100.pth \
    --policy.compile_model=false \
    --policy.gradient_checkpointing=true \
    --policy.dtype=bfloat16 \
    --steps=10000 \
    --policy.device=cuda \
    --batch_size=32
```

## Evaluation 📊

```bash
lerobot-eval \
    --policy.path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT_RM/MINT/outputs/policy_baseline_04_23/checkpoints/020000/pretrained_model \
    --env.type=libero \
    --env.task=libero_10 \
    --eval.batch_size=1 \
    --eval.n_episodes=2 \
    --policy.n_action_steps=4
```



## Two-Stage Rollout Evaluation (VLM S1 Injection) 🔬

### 原理

MINT 的动作生成采用多尺度自回归：S1 (1 token) → S2 (2 tokens) → S3 (4 tokens)，其中 S1 编码了高层行为意图（intent），S2/S3 编码执行细节。

Two-Stage Evaluation 的核心思想是：用外部 VLM 预测 S1 意图 token，注入官方 MINT policy 的自回归循环中，让 Expert Gemma 基于该 S1 自回归生成 S2/S3，最后通过 SDAT decoder 解码为 action chunk 并在 LIBERO 仿真中执行。

```
每一步推理:
  观测 (image + state + task_text)
     │                           │
     ▼                           ▼
  [VLM Predictor]         [MINT Policy PaliGemma]
  image → pred_f →             encode prefix
  quantize → S1 idx            → KV cache
     │                           │
     └────── inject S1 ─────────┘
                  │
                  ▼
         [Expert Gemma (KV cache)]
         si=0: forward SOS → 用注入的 S1 idx (替换采样)
         si=1: 自回归生成 S2 (2 tokens)
         si=2: 自回归生成 S3 (4 tokens)
                  │
                  ▼
         SDAT Decoder → action chunk (16步 × 7DoF)
                  │
                  ▼
         执行前 n_action_steps 步 → LIBERO 环境
```

### 前置条件

1. 已安装 MINT 环境（见上方 Installation）
2. 已训练 VLM f-embedding 预测器（checkpoint 目录）
3. SDAT tokenizer 权重和配置文件（`MINT-official-tokenize/` 目录下）
4. 官方 MINT-libero policy（自动从 HuggingFace 下载）

### 使用方式

```bash

export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache


cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

# 激活环境
conda activate mint

# Two-Stage 评测：VLM 预测 S1 + 官方 Policy 自回归 S2/S3
python -m vlm_s1_predictor.two_stage_eval \
    --vlm_checkpoint ./outputs/vlm_f_lora/step_020000 \
    --mint_policy_path huangrm/MINT-libero \
    --sdat_config ./MINT-official-tokenize/config.yaml \
    --sdat_ckpt ./MINT-official-tokenize/ms_vqvae.pth \
    --suite libero_10 \
    --n_episodes 2 \
    --device cuda

# Baseline 对比（官方 Policy 自主生成 S1+S2+S3，不注入外部 S1）
python -m vlm_s1_predictor.two_stage_eval \
    --mint_policy_path huangrm/MINT-libero \
    --suite libero_10 \
    --n_episodes 20 \
    --baseline
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--vlm_checkpoint` | VLM checkpoint 目录路径 | 无（baseline 模式可省略） |
| `--mint_policy_path` | MINT Policy 路径或 HuggingFace repo ID | `huangrm/MINT-libero` |
| `--sdat_config` | SDAT tokenizer 配置文件 | `./MINT-official-tokenize/config.yaml` |
| `--sdat_ckpt` | SDAT tokenizer 权重文件 | `./MINT-official-tokenize/ms_vqvae.pth` |
| `--suite` | LIBERO benchmark suite 名称 | `libero_10` |
| `--n_episodes` | 每个 task 评测的 episode 数量 | `20` |
| `--max_steps` | 每个 episode 最大步数 | `600` |
| `--device` | 计算设备 | `cuda` |
| `--baseline` | 启用 baseline 模式（不注入 S1） | `False` |
| `--output_dir` | 结果保存目录 | `./outputs/two_stage_eval` |
| `--task_start` | 起始 task 索引（用于分片评测） | `0` |
| `--task_end` | 结束 task 索引（不含） | 全部 tasks |
| `--verbose` | 打印每步信息 | `False` |

### 输出

评测结果保存在 `--output_dir` 下：

- `results_partial.json` — 评测过程中实时保存的部分结果
- `results_tasks.json` — 每个 task 的详细结果
- `results_aggregated.json` — 汇总结果（overall 成功率 + per-task 成功率）

### 实现细节

**S1 注入机制**（`modeling_mint.py`）：

在 `autoregressive_sample_kv_cache` 的循环中，si=0（即 S1 scale）时：
- 仍然执行 forward pass 以正确更新 KV cache
- 但将采样得到的 token index 替换为外部注入的 `inject_s1_idx`
- S2/S3 阶段正常自回归采样，基于注入的 S1 语义生成执行细节

**帧处理策略**：

VLM 训练时使用 4 帧输入（chunk 内均匀采样）。Rollout 时每步只有当前帧，因此维护一个 4 帧 frame buffer：
- 每步 push 当前帧
- 不足 4 帧时重复最早帧填充

**Codebook 兼容性**：

VLM 训练使用的 SDAT codebook 权重与 `huangrm/MINT-libero` 内部的 codebook 完全一致（已验证 max diff = 0.0），S1 token 语义空间相同，可以直接注入。

---

## Citation 📚

If you find this project useful, please cite:

```bibtex
@article{huang2026mimic,
  title={Mimic Intent, Not Just Trajectories},
  author={Huang, Renming and Zeng, Chendong and Tang, Wenjing and Cai, Jintian and Lu, Cewu and Cai, Panpan},
  journal={arXiv preprint arXiv:2602.08602},
  year={2026}
}
```

## Acknowledgement 🙏

This project is built on top of excellent open-source ecosystems.
We sincerely thank the teams behind [LeRobot](https://github.com/huggingface/lerobot)
and [OpenPI](https://github.com/Physical-Intelligence/openpi) for their impactful contributions.

 

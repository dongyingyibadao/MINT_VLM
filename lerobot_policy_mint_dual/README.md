# MINT Dual — 双模式自回归 VLM Policy

基于 LeRobot 框架的双模式（Tokenizer / Policy）自回归 VLM 策略，直接生成 S1/S2/S3 离散 token。

## 安装

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/lerobot_policy_mint_dual
pip install -e .
```

安装后 LeRobot 自动发现插件，`--policy.type=mint_dual` 即可使用。

---

## 环境变量

```bash
# HuggingFace 缓存（必须，无网络时指向本地缓存）
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache

# 离线模式（可选，强制不联网）
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# GPU 显存优化
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# 多卡训练时避免 tokenizer 死锁
export TOKENIZERS_PARALLELISM=false
```

---

## 核心参数说明

| 参数 | 默认值 | 说明 |
|------|--------|------|
| `--policy.pretrained_path` | — | 预训练权重路径（HuggingFace ID 或本地路径） |
| `--policy.vqvae_name_or_path` | — | SDAT/VQVAE checkpoint 路径 |
| `--policy.training_mode` | `curriculum` | 训练模式：`curriculum` / `tokenizer_only` / `policy_only` |
| `--policy.curriculum_switch_step` | `30000` | curriculum 模式下 Phase1→Phase2 的切换步数 |
| `--policy.mixed_tokenizer_ratio` | `0.5` | Phase 2 中 tokenizer 模式概率 |
| `--policy.gradient_checkpointing` | `true` | 梯度检查点，节省显存 |
| `--policy.push_to_hub` | `false` | 是否推送到 HuggingFace Hub |
| `--policy.train_expert_only` | `false` | 仅训练 Expert Gemma（冻结 PaliGemma） |
| `--policy.optimizer_lr` | `2.5e-4` | 学习率 |
| `--policy.optimizer_grad_clip_norm` | `1.0` | 梯度裁剪 |
| `--policy.dtype` | `bfloat16` | 训练精度 |
| `--batch_size` | — | 每卡 batch size |
| `--steps` | `100000` | 实际训练步数（LeRobot 框架参数） |

### training_mode 训练模式

| 模式 | 帧数 | State | 说明 | 用途 |
|------|------|-------|------|------|
| `curriculum` | 4帧→混合 | Phase2有 | Phase1 tokenizer → Phase2 mixed | 完整训练流程（默认） |
| `tokenizer_only` | 4 帧 | 无 | 始终 tokenizer 模式 | 多帧表示学习预训练 |
| `policy_only` | 1 帧 | 有(256bins) | 始终 policy 模式 | 对齐官方 MINT / 对照实验 |

### Curriculum 训练策略（training_mode=curriculum）

```
Step 0 ──────────── curriculum_switch_step ──────────── steps (训练结束)
         Phase 1: tokenizer only (4帧)        Phase 2: mixed (随机切换 tokenizer/policy)
```

- **Phase 1**（step 1 ~ curriculum_switch_step）：使用 4 帧视觉输入，无 state，学习从多帧观测生成离散 token
- **Phase 2**（step curriculum_switch_step+1 ~ 训练结束）：以 `mixed_tokenizer_ratio` 概率随机交替 tokenizer（4帧，无state）和 policy（1帧，有state）模式

---

## 单卡训练

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

lerobot-train \
    --policy.type=mint_dual \
    --policy.repo_id=local/mint_dual \
    --policy.pretrained_path=huangrm/pi05_base \
    --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
    --policy.gradient_checkpointing=true \
    --policy.push_to_hub=false \
    --policy.curriculum_switch_step=30000 \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --dataset.root=/inspire/ssd/project/robot-decision/public/datasets/HuggingFaceVLA/libero \
    --batch_size=4 \
    --steps=100000 \
    --log_freq=100 \
    --save_freq=5000 \
    --output_dir=./outputs/mint_dual
```

单卡显存估算（RTX 4090 48GB）：
- `batch_size=4` + `gradient_checkpointing=true` → ~35GB（可训）
- `batch_size=2` 更安全 → ~25GB

---

## 多卡训练（8×GPU, 120k steps）

使用 `accelerate launch` 进行 DDP 分布式训练。以下为 8 卡 120k 步 curriculum 训练配置：

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE=/inspire/ssd/project/robot-decision/public/zcd/hf_cache/hub
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3

accelerate launch \
    --multi_gpu \
    --num_processes=4 \
    $(which lerobot-train) \
    --policy.type=mint_dual \
    --policy.repo_id=local/mint_dual \
    --policy.pretrained_path=huangrm/pi05_base \
    --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
    --policy.gradient_checkpointing=true \
    --policy.push_to_hub=false \
    --policy.training_mode=curriculum \
    --policy.curriculum_switch_step=6000 \
    --policy.mixed_tokenizer_ratio=0.2 \
    --policy.scheduler_warmup_steps=1000 \
    --policy.scheduler_decay_steps=30000 \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --dataset.root=/inspire/ssd/project/robot-decision/public/datasets/HuggingFaceVLA/libero \
    --policy.dtype=bfloat16 \
    --policy.device=cuda \
    --batch_size=32 \
    --steps=40000 \
    --log_freq=1000 \
    --num_workers=4 \
    --save_freq=4000 \
    --output_dir=./outputs/mint_dual_curriculum_40k_06_09 2>&1 | tee ./outputs/mint_dual_curriculum_40k_06_09.log
```

### Scheduler 参数设计（120k steps）

```
LR
2.5e-4 ┤         ╭─────────╮
       │        /            ╲  cosine decay
       │       /              ╲
       │      /                ╲
2.5e-5 ┤─────╱                  ╲───────────────
       └──────┼──────────────────┼──────────────→ step
            2000             122000
          warmup          decay ends
```

| 参数 | 值 | 说明 |
|------|-----|------|
| `scheduler_warmup_steps` | 2000 | 前 2k 步线性升温至 peak_lr |
| `scheduler_decay_steps` | 120000 | cosine 衰减覆盖全部训练步数 |
| `scheduler_decay_lr` | 2.5e-5 | 最终学习率（peak 的 1/10） |
| `curriculum_switch_step` | 40000 | Phase1 占 1/3（40k tokenizer → 80k mixed） |

### 为什么 40k steps mixed 训练没有收敛？

1. **Phase 1 占比过短**：之前 `curriculum_switch_step=6000` 只给 tokenizer 6k 步预热，进入 Phase 2 后模型还没学会视觉表示
2. **Scheduler decay 过快**：默认 `decay_steps=30000`，在 40k 训练中 LR 在 30k 后就已经降到最低值
3. **有效 batch size 偏大**：`batch_size=8 × 4GPU = 32`，LR 没有相应放大

修正策略：
- Phase 1 占比 1/3（40k/120k），给 tokenizer 充足的预热
- Decay 覆盖全程（120k），LR 持续平滑下降
- 有效 batch size = 2 × 8 = 16，与 baseline 一致

### 多卡通用说明

- `--num_processes=N`：使用 N 张 GPU
- `--mixed_precision=bf16`：混合精度训练（推荐）
- 有效 batch size = `batch_size × num_processes`
- 每卡 `batch_size=2`：tokenizer 模式 4 帧序列长（~1024 visual tokens），2 是安全值
- 每卡 `batch_size=4`：仅 `policy_only` 模式可用（1 帧序列短）

---

## 在线训练 vs 离线训练

### 在线训练（有网络）

直接使用 HuggingFace ID，模型自动下载：

```bash
lerobot-train \
    --policy.type=mint_dual \
    --policy.repo_id=local/mint_dual \
    --policy.pretrained_path=huangrm/pi05_base \
    --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
    --policy.gradient_checkpointing=true \
    --policy.push_to_hub=false \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --dataset.root=/inspire/ssd/project/robot-decision/public/datasets/HuggingFaceVLA/libero \
    --batch_size=4 \
    --steps=100000 \
    --output_dir=./outputs/mint_dual
```

### 离线训练（无网络）

需要提前准备好本地缓存，然后指定环境变量：

```bash
# 方式一：指向已有的 HuggingFace 缓存目录（推荐）
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1

# 方式二：使用完整本地路径（不走 HuggingFace 缓存机制）
lerobot-train \
    --policy.pretrained_path=./pretrained_models/pi05_base \
    ...
```

缓存目录结构（`HF_HOME/hub/`）：
```
models--huangrm--pi05_base/          # 预训练 VLM 权重 (~16.6GB)
models--google--paligemma-3b-pt-224/ # Tokenizer 词表 (~4MB)
```

### 准备离线缓存

在有网络的机器上预下载：
```bash
# 下载模型
huggingface-cli download huangrm/pi05_base
huggingface-cli download google/paligemma-3b-pt-224

# 将 ~/.cache/huggingface 整体复制到目标机器
```

---

## 训练监控

训练日志格式：
```
step:100 smpl:200 ep:0 loss:6.24 grdn:15.3 lr:2.5e-04 updt_s:1.6 data_s:0.01
```

- `loss`：Cross-Entropy loss，理论随机值 = log(512) ≈ 6.24
- `grdn`：梯度范数
- `updt_s`：单步更新耗时（tokenizer~1.6s, policy~0.5s）
- Curriculum 切换时会打印 `[Curriculum] Phase 2 starts at step N`

---

## Baseline 训练（对齐官方 MINT，8卡 120k steps）

为验证训练流程正确性，可先用 `policy_only` 模式复现官方 MINT 结果，再用 `tokenizer_only` 训练多帧 tokenizer。

### Baseline 1: Policy Only（对齐官方 MINT）

与官方 MINT 等价：1 帧视觉 + discretized state + 语言 → 生成 S1/S2/S3 token。
训练成功后 eval 成功率应接近官方 MINT（LIBERO-10 ~85%+）。

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE=/inspire/ssd/project/robot-decision/public/zcd/hf_cache/hub
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3

accelerate launch \
    --multi_gpu \
    --num_processes=4 \
    $(which lerobot-train) \
    --policy.type=mint_dual \
    --policy.repo_id=local/mint_dual_policy_baseline_06_07 \
    --policy.pretrained_path=huangrm/pi05_base \
    --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
    --policy.gradient_checkpointing=true \
    --policy.push_to_hub=false \
    --policy.training_mode=policy_only \
    --policy.scheduler_warmup_steps=1000 \
    --policy.scheduler_decay_steps=30000 \
    --policy.dtype=bfloat16 \
    --policy.device=cuda \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --dataset.root=/inspire/ssd/project/robot-decision/public/datasets/HuggingFaceVLA/libero \
    --batch_size=32 \
    --steps=40000 \
    --log_freq=500 \
    --num_workers=4 \
    --save_freq=4000 \
    --output_dir=./outputs/mint_dual_policy_baseline_06_07 2>&1 | tee ./outputs/mint_dual_policy_baseline_06_07.log






    # accelerate launch \
    # --multi_gpu \
    # --num_processes=4 \
    # --mixed_precision=bf16 \
    # $(which lerobot-train) \
    # --policy.type=mint_dual \
    # --policy.repo_id=local/mint_dual_policy_baseline_06_04 \
    # --policy.pretrained_path=huangrm/pi05_base \
    # --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
    # --policy.gradient_checkpointing=true \
    # --policy.push_to_hub=false \
    # --policy.training_mode=policy_only \
    # --policy.scheduler_warmup_steps=1000 \
    # --policy.scheduler_decay_steps=30000 \
    # --dataset.repo_id=HuggingFaceVLA/libero \
    # --dataset.root=/inspire/ssd/project/robot-decision/public/datasets/HuggingFaceVLA/libero \
    # --batch_size=32 \
    # --steps=40000 \
    # --log_freq=500 \
    # --save_freq=4000 \
    # --output_dir=./outputs/mint_dual_policy_baseline_06_04 2>&1 | tee ./outputs/mint_dual_policy_baseline_06_04.log

```

**预期表现**：
- 单步耗时 `updt_s ≈ 0.55s`（1帧，序列短）
- 有效 batch size = 4 × 4 = 16
- 训练时间 ≈ 40k × 0.55s ≈ 6h
- Prompt 格式: `"Task: pick up red cube, State: 128 130 125 ...;\nAction: "`

### Baseline 2: Tokenizer Only（多帧 tokenizer 预训练）

4 帧视觉 + 语言（无 state）→ 生成 S1/S2/S3 token。用于验证多帧表示学习。

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE=/inspire/ssd/project/robot-decision/public/zcd/hf_cache/hub
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false
export CUDA_VISIBLE_DEVICES=0,1,2,3

accelerate launch \
    --multi_gpu \
    --num_processes=4 \
    --mixed_precision=bf16 \
    $(which lerobot-train) \
    --policy.type=mint_dual \
    --policy.repo_id=local/mint_dual_tokenizer_baseline_06_10 \
    --policy.pretrained_path=huangrm/pi05_base \
    --policy.vqvae_name_or_path=./MINT-official-tokenize/ms_vqvae.pth \
    --policy.gradient_checkpointing=true \
    --policy.push_to_hub=false \
    --policy.training_mode=tokenizer_only \
    --policy.scheduler_warmup_steps=1000 \
    --policy.scheduler_decay_steps=30000 \
    --dataset.repo_id=HuggingFaceVLA/libero \
    --dataset.root=/inspire/ssd/project/robot-decision/public/datasets/HuggingFaceVLA/libero \
    --batch_size=32 \
    --steps=40000 \
    --log_freq=1000 \
    --save_freq=4000 \
    --output_dir=./outputs/mint_dual_tokenizer_baseline_06_10 2>&1 | tee ./outputs/mint_dual_tokenizer_baseline_06_10.log
```

**预期表现**：
- 单步耗时 `updt_s ≈ 1.6s`（4帧，序列长 ~1024 visual tokens）
- 有效 batch size = 2 × 8 = 16
- 训练时间 ≈ 120k × 1.6s ≈ 53h
- Prompt 格式: `"Task: pick up red cube;\nAction: "`（无 state）

---

## 评估（Evaluation）

### 单卡评估（单任务组）

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE=/inspire/ssd/project/robot-decision/public/zcd/hf_cache/hub
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false


CUDA_VISIBLE_DEVICES=2 lerobot-eval \
    --policy.path=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/outputs/mint_dual_policy_baseline_06_07/checkpoints/028000/pretrained_model \
    --env.type=libero \
    --env.task=libero_goal \
    --eval.batch_size=1 \
    --eval.n_episodes=10 \
    --seed=42 \
    --policy.n_action_steps=4 \
    --output_dir=./outputs/eval/mint_dual_policy_baseline_06_07/28000
```

### 多卡并行评估（4 个 LIBERO 任务组同时跑）

```bash
source /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/bin/activate
conda activate mint
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

export HF_HUB_OFFLINE=1
export TRANSFORMERS_OFFLINE=1
export HF_HUB_CACHE=/inspire/ssd/project/robot-decision/public/zcd/hf_cache/hub
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export TOKENIZERS_PARALLELISM=false

CUDNN=/inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/miniconda3/envs/mint/lib/python3.12/site-packages/nvidia/cudnn/lib
CKPT=outputs/mint_dual_policy_baseline_06_04/checkpoints/028000/pretrained_model
OUT=outputs/eval/mint_dual_policy_baseline_06_04

CUDA_VISIBLE_DEVICES=0 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_10 \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  --output_dir=${OUT}_libero10 &

CUDA_VISIBLE_DEVICES=1 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_object \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  --output_dir=${OUT}_libero_object &

CUDA_VISIBLE_DEVICES=2 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_spatial \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  --output_dir=${OUT}_libero_spatial &

CUDA_VISIBLE_DEVICES=3 LD_LIBRARY_PATH=$CUDNN:$LD_LIBRARY_PATH \
lerobot-eval --policy.path=$CKPT --env.type=libero --env.task=libero_goal \
  --eval.batch_size=1 --eval.n_episodes=20 --seed=42 --policy.n_action_steps=4 \
  --output_dir=${OUT}_libero_goal &

wait
echo "All evaluations finished."
```

### 评估参数说明

| 参数 | 说明 |
|------|------|
| `--policy.path` | 训练好的 checkpoint 路径（`pretrained_model` 目录） |
| `--env.task` | 任务组：`libero_10`, `libero_object`, `libero_spatial`, `libero_goal` |
| `--eval.n_episodes` | 每个 task 运行的 episode 数（推荐 ≥20 以获得统计意义） |
| `--policy.n_action_steps` | 每次预测后执行的步数（官方默认 4） |
| `--eval.batch_size` | 评估时并行 episode 数（1 最稳定） |
| `--seed` | 随机种子，确保可复现 |
| `--output_dir` | 评估结果输出目录（含 `eval_info.json` 和 `videos/`） |

---

### 三种训练配置对比

| 对比项 | policy_only | tokenizer_only | curriculum |
|--------|-------------|----------------|------------|
| 输入帧数 | 1 帧 | 4 帧 | 4帧→混合 |
| State 嵌入 | 有（256 bins） | 无 | Phase2有 |
| 单步耗时 | ~0.55s | ~1.6s | ~1.1s 平均 |
| 每卡 batch_size | 4 | 2 | 2 |
| 8卡有效 bs | 32 | 16 | 16 |
| 预估时间 (120k) | ~18h | ~53h | ~37h |
| 对齐目标 | 官方 MINT | 多帧 tokenizer | 完整双模式 |

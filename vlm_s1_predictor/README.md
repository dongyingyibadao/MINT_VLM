# VLM f-Embedding Predictor

验证性实验：VLM 能否仅从视觉+语言输入预测 SDAT encoder 的连续输出 `f`？

## 架构

```
训练目标提取（离线）:
  action_chunk (B,16,7) → SDAT encoder → quant_conv → f (B,32,4) → flatten → (B,128)

VLM 预测（在线训练）:
  4帧图像 (B,4,3,224,224) + 任务文本
    → PaliGemma (SigLIP + Gemma-2B)
    → masked mean-pool
    → Linear(2048, 128)
    → pred_f (B,128)

微调模式:
  LoRA模式: 冻结全部 → 注入 LoRA(r=16, q_proj/v_proj) → 训练 ~2M 参数
  全量模式: 冻结视觉塔(SigLIP) → 解冻整个 Gemma-2B → 训练 ~2.5B 参数

Loss = MSE(pred_f, gt_f) + 0.3 * (1 - cosine_sim(pred_f, gt_f))
```

## 环境

```bash
conda activate mint
```

依赖: PyTorch 2.7+, transformers 4.57+, peft, pyarrow, safetensors

## 使用流程

### Step 0: 提取 f-embedding 目标（只需运行一次）

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

python -m vlm_s1_predictor.extract_s1_targets \
    --dataset_root /inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero \
    --output vlm_s1_predictor/f_targets.npz
```

输出: `f_targets.npz` (~238 MB)，包含:
- `f_embeddings` (248070, 128) float32
- `action_chunks` (248070, 16, 7) float32
- `episode_indices` (248070,) int32
- `start_frames` (248070,) int32

### Step 1: 训练

支持两种微调模式，通过环境变量 `FINETUNE_MODE` 切换：
- `lora`（默认）: 仅训练 LoRA 适配器 + 投影头，~2M 可训练参数
- `full`: 解冻整个 Gemma-2B 语言模型 + 投影头，~2.5B 可训练参数

#### LoRA 微调（默认）

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

# 单卡
TORCH_CUDNN_V8_API_DISABLED=1 python -m vlm_s1_predictor.train

# 多卡 DDP（推荐 8卡 H200）
TORCH_CUDNN_V8_API_DISABLED=1 torchrun --nproc_per_node=8 -m vlm_s1_predictor.train
```

#### 全量微调

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT

# 单卡（需 80GB 显存）
TORCH_CUDNN_V8_API_DISABLED=1 FINETUNE_MODE=full python -m vlm_s1_predictor.train

# 多卡 DDP（推荐 8卡 H200）
TORCH_CUDNN_V8_API_DISABLED=1 FINETUNE_MODE=full torchrun --nproc_per_node=8 -m vlm_s1_predictor.train 2>&1 | tee outputs/vlm_f_100000/train_full_100000.log
```

#### 自定义参数（通过环境变量）

```bash
DATASET_ROOT=/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero F_TARGETS=./vlm_s1_predictor/f_targets.npz OUTPUT_DIR=./outputs/vlm_f_100000 FINETUNE_MODE=full torchrun --nproc_per_node=8 --master_port=29501 -m vlm_s1_predictor.train 2>&1 | tee ./outputs/vlm_f_100000/train_full_100000.log
```

### Step 2: 评估

评估脚本会自动检测 checkpoint 类型（LoRA 或全量微调），无需手动指定：

```bash
python -m vlm_s1_predictor.evaluate \
    --checkpoint_dir /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT/outputs/vlm_f/step_020000 \
    --f_targets ./vlm_s1_predictor/f_targets.npz
```

评估输出三层指标:
1. **Embedding级**: pred_f vs gt_f 的 MSE 和余弦相似度
2. **Token级**: 各尺度 (S1/S2/S3) token 准确率
3. **Action级**: 解码后的动作 MSE 和夹爪准确率

## 训练配置

### 通用参数

| 参数 | 值 | 说明 |
|------|------|------|
| steps | 20,000 | 总训练步数 |
| batch_size | 16 | 单卡 batch size (有效 batch = 16 × N_GPU) |
| proj_lr | 5e-4 | 投影头学习率 |
| warmup_steps | 1,000 | 线性 warmup |
| cosine_weight | 0.3 | 余弦 loss 权重 |
| grad_clip | 1.0 | 梯度裁剪 |
| save_freq | 2,000 | 保存频率 |
| train_ratio | 0.8 | 训练集占比（按 episode 划分） |

### LoRA 模式参数

| 参数 | 值 | 说明 |
|------|------|------|
| lr | 1e-4 | LoRA 学习率 |
| lora_r | 16 | LoRA rank |
| lora_alpha | 32 | LoRA alpha |
| lora_target_modules | q_proj, v_proj | 目标模块 |
| 可训练参数 | ~2M | |

### 全量微调模式参数

| 参数 | 值 | 说明 |
|------|------|------|
| full_ft_lr | 2e-5 | 语言模型学习率（比 LoRA 低一个量级） |
| 可训练参数 | ~2.5B | |

## 显存估计

| 配置 | 模式 | 峰值显存 |
|------|------|----------|
| 单卡 bs=16 (H200 80GB) | LoRA | ~45 GB |
| 单卡 bs=8 (4090/H200) | LoRA | ~28 GB |
| 单卡 bs=16 (H200 80GB) | 全量微调 | ~70 GB |
| 8卡 DDP bs=16 (H200) | 全量微调 | ~70 GB/卡 |

## Checkpoint 结构

训练产出的 checkpoint 目录因模式不同而异：

```
# LoRA 模式
outputs/vlm_f/step_010000/
├── lora_adapters/       — LoRA 适配器权重 (~26MB)
├── proj_head.pt         — 投影头权重
└── train_config.json    — 记录 finetune_mode

# 全量微调模式
outputs/vlm_f/step_010000/
├── language_model.pt    — 完整 Gemma-2B 权重 (~5GB)
├── proj_head.pt         — 投影头权重
└── train_config.json    — 记录 finetune_mode
```

评估脚本根据目录内容自动判断加载方式。

## 数据划分

采用 episode 级别的 80/20 划分（seed=42 确定性打乱）：
- 训练集: 1354 个 episode, ~198K chunks
- 测试集: 339 个 episode, ~50K chunks
- 同一 episode 的所有 chunk 不会跨 split

## 文件结构

```
vlm_s1_predictor/
├── __init__.py          — 导出
├── config.py            — VLMTrainConfig 数据类
├── dataset.py           — LiberoChunkDataset + DataLoader
├── model.py             — VLMForFPrediction (PaliGemma + LoRA + proj)
├── train.py             — 训练入口 (支持单卡/DDP)
├── evaluate.py          — 三层离线评估 (embedding/token/action)
├── two_stage_eval.py    — 在线 Rollout 评测 (VLM S1 注入 + LIBERO 仿真)
├── extract_s1_targets.py — 离线提取 f_targets.npz
├── sdat_utils.py        — SDAT 工具函数
└── f_targets.npz        — 预提取目标 (运行 extract 后生成)
```

## 关键路径

- SDAT 配置: `MINT-official-tokenize/config.yaml`
- SDAT 权重: `MINT-official-tokenize/ms_vqvae.pth`
- VLM 预训练权重: `pretrained_models/pi05_base/` (已下载到本地，离线可用)
- Tokenizer: `pretrained_models/paligemma-3b-pt-224/` (已下载到本地，离线可用)
- 数据集: `/inspire/hdd/project/robot-decision/public/datasets/HuggingFaceVLA_cus/libero`

## 短 episode 处理

对于帧数 < 16 的 episode，采用 **repeat-last-action** padding（与 SDAT/MINT 一致）：
- 动作: 重复最后一帧动作填充到 16
- 图像: 重复最后一帧有效图像

当前 Libero 数据集所有 episode ≥ 75 帧，此逻辑为防御性设计。

## 预期结果

- S1 token 准确率最高（粗粒度意图容易从 VL 预测）
- S3 token 准确率最低（精细执行细节难以预测）
- 如果 S1 准确率显著高于随机 (1/512)，则验证了 VLM 能对齐粗粒度动作意图

## Two-Stage Rollout Evaluation (在线 Rollout 评测)

### 动机

离线评测（MSE / token accuracy）过于严格——同一个 intent 可对应多条合理动作序列，token 精确匹配率不能完全反映实际能力。Two-Stage Rollout 在 LIBERO 仿真环境中测量实际任务执行成功率，是更有意义的评测方式。

### 原理

将 VLM 预测的 S1 意图 token 注入官方 MINT policy 的自回归循环：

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
         si=0: forward SOS → 用注入的 S1 idx (替换采样结果)
         si=1: 自回归采样 S2 (2 tokens)
         si=2: 自回归采样 S3 (4 tokens)
                  │
                  ▼
         SDAT Decoder → action chunk (16步 × 7DoF)
                  │
                  ▼
         执行前 n_action_steps 步 → LIBERO 环境
```

核心修改：在 `modeling_mint.py` 的 `autoregressive_sample_kv_cache` 中，si=0 时仍执行 forward pass（更新 KV cache），但将采样的 token 替换为外部注入的 `inject_s1_idx`。S2/S3 阶段正常自回归。

### 帧处理策略

VLM 训练时输入 4 帧（chunk 内均匀采样 [0,5,10,15]）。Rollout 时每步只有当前帧，因此维护 4 帧 frame buffer：
- 每步 push 当前帧
- 不足 4 帧时重复最早帧填充

### 前置条件

1. 已安装 MINT 环境（含 LIBERO 依赖）
2. 已训练 VLM f-embedding 预测器（Step 1 的产出）
3. SDAT tokenizer：`MINT-official-tokenize/config.yaml` + `ms_vqvae.pth`
4. 官方 MINT-libero policy（本地缓存或从 HuggingFace 加载）

### 运行

```bash
cd /inspire/ssd/project/robot-decision/laijunxi-CZXS25230141/MINT
conda activate mint

# 使用本地 HuggingFace 缓存（避免重新下载 6.6GB 权重）
export HF_HOME=/inspire/ssd/project/robot-decision/public/zcd/hf_cache

# Two-Stage 评测：VLM 预测 S1 + 官方 Policy 自回归 S2/S3
python -m vlm_s1_predictor.two_stage_eval \
    --vlm_checkpoint ./outputs/vlm_f_lora/step_020000 \
    --mint_policy_path huangrm/MINT-libero \
    --sdat_config ./MINT-official-tokenize/config.yaml \
    --sdat_ckpt ./MINT-official-tokenize/ms_vqvae.pth \
    --suite libero_10 \
    --n_episodes 20 \
    --device cuda

# Baseline 对比（官方 Policy 自己生成全部 S1+S2+S3，不注入外部 S1）
python -m vlm_s1_predictor.two_stage_eval \
    --mint_policy_path huangrm/MINT-libero \
    --suite libero_10 \
    --n_episodes 20 \
    --baseline
```

### 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--vlm_checkpoint` | VLM checkpoint 目录 | 无（baseline 可省略） |
| `--mint_policy_path` | MINT Policy 路径或 HF repo ID | `huangrm/MINT-libero` |
| `--sdat_config` | SDAT 配置文件 | `./MINT-official-tokenize/config.yaml` |
| `--sdat_ckpt` | SDAT 权重文件 | `./MINT-official-tokenize/ms_vqvae.pth` |
| `--suite` | LIBERO benchmark suite | `libero_10` |
| `--n_episodes` | 每 task episode 数 | `20` |
| `--max_steps` | 每 episode 最大步数 | `600` |
| `--device` | 计算设备 | `cuda` |
| `--baseline` | 不注入 S1，纯官方 policy | `False` |
| `--output_dir` | 结果保存目录 | `./outputs/two_stage_eval` |
| `--task_start` | 起始 task 索引 | `0` |
| `--task_end` | 结束 task 索引（不含） | 全部 |
| `--verbose` | 打印逐步信息 | `False` |

### 输出

结果保存在 `--output_dir`：

- `results_partial.json` — 实时保存的部分结果（评测中断可恢复查看）
- `results_tasks.json` — 每个 task 的详细成功率
- `results_aggregated.json` — 汇总（overall mean success rate + per-task）

### Codebook 兼容性

VLM 训练使用的 SDAT codebook 与 `huangrm/MINT-libero` 内部 codebook 权重完全一致（验证 max diff = 0.0），S1 token 语义空间相同，可直接注入。

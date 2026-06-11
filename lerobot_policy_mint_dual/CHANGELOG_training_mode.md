# CHANGELOG: training_mode 参数支持

## 修改日期: 2026-06-03

## 修改内容

### 新增参数: `--policy.training_mode`

在 `configuration_mint_dual.py` 和 `modeling_mint_dual.py` 中新增了 `training_mode` 参数，
支持三种训练模式：

| 模式 | 值 | 说明 |
|------|-----|------|
| Curriculum | `curriculum` (默认) | Phase1 tokenizer → Phase2 mixed（原有行为） |
| Tokenizer Only | `tokenizer_only` | 始终使用 4 帧 tokenizer 模式 |
| Policy Only | `policy_only` | 始终使用 1 帧 policy 模式 |

### 修改文件

1. **`configuration_mint_dual.py`**
   - 新增字段 `training_mode: str = "curriculum"`

2. **`modeling_mint_dual.py`**
   - 将 `forward()` 中的 mode 选择逻辑抽取为 `_resolve_training_mode()` 方法
   - 根据 `config.training_mode` 分发到不同策略

### 使用方式

```bash
# Tokenizer Only（4帧，验证多帧表示学习）
lerobot-train --policy.training_mode=tokenizer_only ...

# Policy Only（1帧，验证单帧策略学习）
lerobot-train --policy.training_mode=policy_only ...

# Curriculum（默认，Phase1 tokenizer → Phase2 mixed）
lerobot-train --policy.training_mode=curriculum ...
```

### 性能对比（单步耗时, batch_size=2, RTX 4090）

| 模式 | 单步耗时 | 说明 |
|------|---------|------|
| tokenizer_only | ~1.64s | 4帧 × 256 visual tokens = 1024 tokens prefix |
| policy_only | ~0.57s | 1帧 × 256 visual tokens = 256 tokens prefix |
| curriculum (Phase2) | ~0.97s 平均 | 随机混合 tokenizer/policy |

### 验证结果

三种模式均通过 10-15 步测试，loss 正常下降：
- `tokenizer_only`: loss 7.48 → 6.83
- `policy_only`: loss 7.06 → 6.85
- `curriculum`: loss 7.52 → 6.68, Phase 2 在 step 10 正确触发

### 同时修复的 Bug

- 修复了 policy 模式下 `img_masks` 维度不匹配的 IndexError
  - 原因：`MINTDualPytorch.forward()` 中重复做了帧裁剪（`_preprocess_images` 已处理）
  - 修复：移除 `forward()` 和 `sample_actions()` 中冗余的帧裁剪代码

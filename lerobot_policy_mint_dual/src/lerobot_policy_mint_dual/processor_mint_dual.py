#!/usr/bin/env python
"""Preprocessor pipeline for MINTDual policy.

Outputs two sets of language tokens:
- observation.language.tokens / attention_mask — prompt WITHOUT state (for tokenizer mode)
- observation.language.tokens_with_state / attention_mask_with_state — prompt WITH discretized state (for policy mode)
"""

from copy import deepcopy
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch

from lerobot.configs.types import FeatureType, PipelineFeatureType, PolicyFeature
from lerobot.processor import (
    AddBatchDimensionProcessorStep,
    DeviceProcessorStep,
    NormalizerProcessorStep,
    PolicyAction,
    PolicyProcessorPipeline,
    ProcessorStep,
    ProcessorStepRegistry,
    RenameObservationsProcessorStep,
    TokenizerProcessorStep,
    UnnormalizerProcessorStep,
)
from lerobot.processor.converters import policy_action_to_transition, transition_to_policy_action
from lerobot.processor.core import EnvTransition, TransitionKey
from lerobot.utils.constants import (
    OBS_STATE,
    OBS_LANGUAGE_ATTENTION_MASK,
    OBS_LANGUAGE_TOKENS,
    POLICY_POSTPROCESSOR_DEFAULT_NAME,
    POLICY_PREPROCESSOR_DEFAULT_NAME,
)

from .configuration_mint_dual import MINTDualConfig
from lerobot_policy_mint.modeling_mint import pad_vector

OBS_LANGUAGE_TOKENS_WITH_STATE = "observation.language.tokens_with_state"
OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE = "observation.language.attention_mask_with_state"


@ProcessorStepRegistry.register(name="mint_dual_prepare_dual_prompt_step")
@dataclass
class MINTDualPrepareDualPromptStep(ProcessorStep):
    """Prepare two prompts: one without state (tokenizer mode), one with discretized state (policy mode).

    After NormalizerProcessorStep, state is in [-1, 1] (QUANTILES normalization).
    Discretizes state into 256 bins following official MINT.
    """

    max_state_dim: int = 32
    task_key: str = "task"
    tokenizer_name: str = "google/paligemma-3b-pt-224"
    max_length: int = 200
    padding_side: str = "right"
    padding: str = "max_length"
    truncation: bool = True

    _tokenizer: Any = field(default=None, init=False, repr=False)

    def __post_init__(self):
        from transformers import AutoTokenizer
        self._tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name)

    def __call__(self, transition: EnvTransition) -> EnvTransition:
        transition = transition.copy()

        observation = transition.get(TransitionKey.OBSERVATION, {})
        state = observation.get(OBS_STATE)
        tasks = transition.get(TransitionKey.COMPLEMENTARY_DATA, {}).get(self.task_key)

        if tasks is None:
            raise ValueError("No task found in complementary data")

        # Build prompt WITHOUT state (for tokenizer mode)
        prompts_no_state = []
        for task in tasks:
            cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
            prompts_no_state.append(f"Task: {cleaned_text};\nAction: ")

        # Tokenize no-state prompt
        tokenized_no_state = self._tokenizer(
            prompts_no_state,
            max_length=self.max_length,
            truncation=self.truncation,
            padding=self.padding,
            padding_side=self.padding_side,
            return_tensors="pt",
        )

        # Build prompt WITH discretized state (for policy mode)
        if state is not None:
            state_for_prompt = deepcopy(state)
            # Multi-frame state (B, N, state_dim) → take only current frame (frame 0)
            if state_for_prompt.ndim == 3:
                state_for_prompt = state_for_prompt[:, 0]
            state_padded = pad_vector(state_for_prompt, self.max_state_dim)
            state_np = state_padded.cpu().numpy()
            discretized_states = np.digitize(state_np, bins=np.linspace(-1, 1, 256 + 1)[:-1]) - 1

            prompts_with_state = []
            for i, task in enumerate(tasks):
                cleaned_text = task.strip().replace("_", " ").replace("\n", " ")
                state_str = " ".join(map(str, discretized_states[i]))
                prompts_with_state.append(f"Task: {cleaned_text}, State: {state_str};\nAction: ")
        else:
            prompts_with_state = prompts_no_state

        # Tokenize with-state prompt
        tokenized_with_state = self._tokenizer(
            prompts_with_state,
            max_length=self.max_length,
            truncation=self.truncation,
            padding=self.padding,
            padding_side=self.padding_side,
            return_tensors="pt",
        )

        # Detect device from existing tensors
        target_device = None
        for value in observation.values():
            if isinstance(value, torch.Tensor):
                target_device = value.device
                break

        # Write both token sets into observation
        new_observation = dict(observation)

        tokens_no_state = tokenized_no_state["input_ids"]
        mask_no_state = tokenized_no_state["attention_mask"].to(dtype=torch.bool)
        tokens_with_state = tokenized_with_state["input_ids"]
        mask_with_state = tokenized_with_state["attention_mask"].to(dtype=torch.bool)

        if target_device is not None:
            tokens_no_state = tokens_no_state.to(target_device)
            mask_no_state = mask_no_state.to(target_device)
            tokens_with_state = tokens_with_state.to(target_device)
            mask_with_state = mask_with_state.to(target_device)

        new_observation[OBS_LANGUAGE_TOKENS] = tokens_no_state
        new_observation[OBS_LANGUAGE_ATTENTION_MASK] = mask_no_state
        new_observation[OBS_LANGUAGE_TOKENS_WITH_STATE] = tokens_with_state
        new_observation[OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE] = mask_with_state

        transition[TransitionKey.OBSERVATION] = new_observation

        # Set task to prompts_no_state (in case downstream steps need it)
        transition[TransitionKey.COMPLEMENTARY_DATA][self.task_key] = prompts_no_state

        return transition

    def transform_features(
        self, features: dict[PipelineFeatureType, dict[str, PolicyFeature]]
    ) -> dict[PipelineFeatureType, dict[str, PolicyFeature]]:
        obs_features = features[PipelineFeatureType.OBSERVATION]

        if OBS_LANGUAGE_TOKENS not in obs_features:
            obs_features[OBS_LANGUAGE_TOKENS] = PolicyFeature(
                type=FeatureType.LANGUAGE, shape=(self.max_length,)
            )
        if OBS_LANGUAGE_ATTENTION_MASK not in obs_features:
            obs_features[OBS_LANGUAGE_ATTENTION_MASK] = PolicyFeature(
                type=FeatureType.LANGUAGE, shape=(self.max_length,)
            )
        if OBS_LANGUAGE_TOKENS_WITH_STATE not in obs_features:
            obs_features[OBS_LANGUAGE_TOKENS_WITH_STATE] = PolicyFeature(
                type=FeatureType.LANGUAGE, shape=(self.max_length,)
            )
        if OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE not in obs_features:
            obs_features[OBS_LANGUAGE_ATTENTION_MASK_WITH_STATE] = PolicyFeature(
                type=FeatureType.LANGUAGE, shape=(self.max_length,)
            )

        return features


def make_mint_dual_pre_post_processors(
    config: MINTDualConfig,
    dataset_stats: dict[str, dict[str, torch.Tensor]] | None = None,
    pretrained_path: str | None = None,
) -> tuple[
    PolicyProcessorPipeline[dict[str, Any], dict[str, Any]],
    PolicyProcessorPipeline[PolicyAction, PolicyAction],
]:
    """Construct pre/post-processor pipelines for MINTDual policy.

    Pipeline order:
    1. RenameObservations
    2. AddBatchDimension
    3. Normalizer (STATE → QUANTILES maps to [-1, 1])
    4. MINTDualPrepareDualPromptStep (discretizes state, builds both prompts, tokenizes both)
    5. Device

    When pretrained_path is provided and dataset_stats is None (eval mode),
    loads normalizer stats from the checkpoint's saved safetensors file.
    """
    from pathlib import Path
    import safetensors.torch

    normalizer_stats = dataset_stats
    if normalizer_stats is None and pretrained_path is not None:
        state_file = Path(pretrained_path) / "policy_preprocessor_step_2_normalizer_processor.safetensors"
        if state_file.exists():
            raw = safetensors.torch.load_file(str(state_file))
            normalizer_stats = {}
            for flat_key, tensor in raw.items():
                key, stat_name = flat_key.rsplit(".", 1)
                if key not in normalizer_stats:
                    normalizer_stats[key] = {}
                normalizer_stats[key][stat_name] = tensor

    input_steps: list[ProcessorStep] = [
        RenameObservationsProcessorStep(rename_map={}),
        AddBatchDimensionProcessorStep(),
        NormalizerProcessorStep(
            features={**config.input_features, **config.output_features},
            norm_map=config.normalization_mapping,
            stats=normalizer_stats,
        ),
        MINTDualPrepareDualPromptStep(
            max_state_dim=config.max_state_dim,
            tokenizer_name=config.tokenizer_name_or_path,
            max_length=config.tokenizer_max_length,
        ),
        DeviceProcessorStep(device=config.device),
    ]

    output_steps: list[ProcessorStep] = [
        UnnormalizerProcessorStep(
            features=config.output_features,
            norm_map=config.normalization_mapping,
            stats=normalizer_stats,
        ),
        DeviceProcessorStep(device="cpu"),
    ]

    return (
        PolicyProcessorPipeline[dict[str, Any], dict[str, Any]](
            steps=input_steps,
            name=POLICY_PREPROCESSOR_DEFAULT_NAME,
        ),
        PolicyProcessorPipeline[PolicyAction, PolicyAction](
            steps=output_steps,
            name=POLICY_POSTPROCESSOR_DEFAULT_NAME,
            to_transition=policy_action_to_transition,
            to_output=transition_to_policy_action,
        ),
    )

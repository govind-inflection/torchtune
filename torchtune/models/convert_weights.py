# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

import re

from typing import Any, Optional

import torch

# state dict key mappings from Meta's format to torchtune's format
_FROM_META = {
    "tok_embeddings.weight": "tok_embeddings.weight",
    "norm.weight": "norm.scale",
    "output.weight": "output.weight",
    "layers.{}.attention.wk.weight": "layers.{}.attn.k_proj.weight",
    "layers.{}.attention.wq.weight": "layers.{}.attn.q_proj.weight",
    "layers.{}.attention.wv.weight": "layers.{}.attn.v_proj.weight",
    "layers.{}.attention.wo.weight": "layers.{}.attn.output_proj.weight",
    "layers.{}.attention_norm.weight": "layers.{}.sa_norm.scale",
    "layers.{}.ffn_norm.weight": "layers.{}.mlp_norm.scale",
    "layers.{}.feed_forward.w1.weight": "layers.{}.mlp.w1.weight",
    "layers.{}.feed_forward.w2.weight": "layers.{}.mlp.w2.weight",
    "layers.{}.feed_forward.w3.weight": "layers.{}.mlp.w3.weight",
    # lora weights
    "layers.{}.attention.wq.lora_a.weight": "layers.{}.attn.q_proj.lora_a.weight",
    "layers.{}.attention.wq.lora_b.weight": "layers.{}.attn.q_proj.lora_b.weight",
    "layers.{}.attention.wk.lora_a.weight": "layers.{}.attn.k_proj.lora_a.weight",
    "layers.{}.attention.wk.lora_b.weight": "layers.{}.attn.k_proj.lora_b.weight",
    "layers.{}.attention.wv.lora_a.weight": "layers.{}.attn.v_proj.lora_a.weight",
    "layers.{}.attention.wv.lora_b.weight": "layers.{}.attn.v_proj.lora_b.weight",
    "layers.{}.attention.wo.lora_a.weight": "layers.{}.attn.output_proj.lora_a.weight",
    "layers.{}.attention.wo.lora_b.weight": "layers.{}.attn.output_proj.lora_b.weight",
}

# state dict key mappings from HF's format to torchtune's format
_FROM_HF = {
    "model.embed_tokens.weight": "tok_embeddings.weight",
    "model.layers.{}.self_attn.q_proj.weight": "layers.{}.attn.q_proj.weight",
    "model.layers.{}.self_attn.k_proj.weight": "layers.{}.attn.k_proj.weight",
    "model.layers.{}.self_attn.v_proj.weight": "layers.{}.attn.v_proj.weight",
    "model.layers.{}.self_attn.o_proj.weight": "layers.{}.attn.output_proj.weight",
    "model.layers.{}.self_attn.rotary_emb.inv_freq": None,
    "model.layers.{}.mlp.gate_proj.weight": "layers.{}.mlp.w1.weight",
    "model.layers.{}.mlp.up_proj.weight": "layers.{}.mlp.w3.weight",
    "model.layers.{}.mlp.down_proj.weight": "layers.{}.mlp.w2.weight",
    "model.layers.{}.input_layernorm.weight": "layers.{}.sa_norm.scale",
    "model.layers.{}.post_attention_layernorm.weight": "layers.{}.mlp_norm.scale",
    "model.norm.weight": "norm.scale",
    "lm_head.weight": "output.weight",
}


def get_mapped_key(key: str, mapping_dict: dict[str, str]) -> str:
    try:
        # Checks if there is a layer # in the key
        if any(k.isdigit() for k in key.split(".")):
            # Replace layer number with "{}" to create key for lookup
            abstract_key = re.sub(r"(\.\d+)", ".{}", key)
            layer_num = re.search(r"\d+", key).group(0)
            new_key = mapping_dict[abstract_key]
            new_key = new_key.format(layer_num)
        else:
            new_key = mapping_dict[key]
    except KeyError as e:
        raise Exception(
            f'Error converting the state dict. Found unexpected key: "{key}". '
            "Please make sure you're loading a checkpoint with the right format. "
        ) from e

    return new_key


# MoLoRA adapter key mappings from torchtune's format to HF's format
_MOLORA_TUNE_TO_HF = {
    # Attention layers
    "layers.{}.attn.q_proj.logit_scale": "model.layers.{}.self_attn.q_proj.logit_scale",
    "layers.{}.attn.q_proj.router.weight": "model.layers.{}.self_attn.q_proj.router.weight",
    "layers.{}.attn.q_proj.molora_a.{}.weight": "model.layers.{}.self_attn.q_proj.molora_a.{}.weight",
    "layers.{}.attn.q_proj.molora_b.{}.weight": "model.layers.{}.self_attn.q_proj.molora_b.{}.weight",
    
    "layers.{}.attn.k_proj.logit_scale": "model.layers.{}.self_attn.k_proj.logit_scale",
    "layers.{}.attn.k_proj.router.weight": "model.layers.{}.self_attn.k_proj.router.weight",
    "layers.{}.attn.k_proj.molora_a.{}.weight": "model.layers.{}.self_attn.k_proj.molora_a.{}.weight",
    "layers.{}.attn.k_proj.molora_b.{}.weight": "model.layers.{}.self_attn.k_proj.molora_b.{}.weight",
    
    "layers.{}.attn.v_proj.logit_scale": "model.layers.{}.self_attn.v_proj.logit_scale",
    "layers.{}.attn.v_proj.router.weight": "model.layers.{}.self_attn.v_proj.router.weight",
    "layers.{}.attn.v_proj.molora_a.{}.weight": "model.layers.{}.self_attn.v_proj.molora_a.{}.weight",
    "layers.{}.attn.v_proj.molora_b.{}.weight": "model.layers.{}.self_attn.v_proj.molora_b.{}.weight",
    
    "layers.{}.attn.output_proj.logit_scale": "model.layers.{}.self_attn.o_proj.logit_scale",
    "layers.{}.attn.output_proj.router.weight": "model.layers.{}.self_attn.o_proj.router.weight",
    "layers.{}.attn.output_proj.molora_a.{}.weight": "model.layers.{}.self_attn.o_proj.molora_a.{}.weight",
    "layers.{}.attn.output_proj.molora_b.{}.weight": "model.layers.{}.self_attn.o_proj.molora_b.{}.weight",
    
    # MLP layers
    "layers.{}.mlp.w1.logit_scale": "model.layers.{}.mlp.gate_proj.logit_scale",
    "layers.{}.mlp.w1.router.weight": "model.layers.{}.mlp.gate_proj.router.weight",
    "layers.{}.mlp.w1.molora_a.{}.weight": "model.layers.{}.mlp.gate_proj.molora_a.{}.weight",
    "layers.{}.mlp.w1.molora_b.{}.weight": "model.layers.{}.mlp.gate_proj.molora_b.{}.weight",
    
    "layers.{}.mlp.w2.logit_scale": "model.layers.{}.mlp.down_proj.logit_scale",
    "layers.{}.mlp.w2.router.weight": "model.layers.{}.mlp.down_proj.router.weight",
    "layers.{}.mlp.w2.molora_a.{}.weight": "model.layers.{}.mlp.down_proj.molora_a.{}.weight",
    "layers.{}.mlp.w2.molora_b.{}.weight": "model.layers.{}.mlp.down_proj.molora_b.{}.weight",
    
    "layers.{}.mlp.w3.logit_scale": "model.layers.{}.mlp.up_proj.logit_scale",
    "layers.{}.mlp.w3.router.weight": "model.layers.{}.mlp.up_proj.router.weight",
    "layers.{}.mlp.w3.molora_a.{}.weight": "model.layers.{}.mlp.up_proj.molora_a.{}.weight",
    "layers.{}.mlp.w3.molora_b.{}.weight": "model.layers.{}.mlp.up_proj.molora_b.{}.weight",
}


def get_molora_mapped_key(key: str, mapping_dict: dict[str, str]) -> str:
    """
    Convert MoLoRA keys with dynamic layer and block numbers.
    Handles keys like 'layers.9.attn.q_proj.molora_a.2.weight' 
    to 'model.layers.9.self_attn.q_proj.molora_a.2.weight'
    """
    try:
        # Extract layer number and block number if present
        layer_match = re.search(r"layers\.(\d+)", key)
        block_match = re.search(r"molora_[ab]\.(\d+)", key)
        
        if layer_match:
            layer_num = layer_match.group(1)
            # Replace layer number with "{}" to create key for lookup
            abstract_key = re.sub(r"layers\.\d+", "layers.{}", key)
            
            if block_match:
                block_num = block_match.group(1)
                # Replace block number with "{}" to create key for lookup
                # Need to handle both molora_a and molora_b
                if "molora_a" in key:
                    abstract_key = re.sub(r"molora_a\.\d+", "molora_a.{}", abstract_key)
                elif "molora_b" in key:
                    abstract_key = re.sub(r"molora_b\.\d+", "molora_b.{}", abstract_key)
                new_key = mapping_dict[abstract_key]
                new_key = new_key.format(layer_num, block_num)
            else:
                # No block number (for router, logit_scale, etc.)
                new_key = mapping_dict[abstract_key]
                new_key = new_key.format(layer_num)
        else:
            new_key = mapping_dict[key]
    except KeyError as e:
        raise Exception(
            f'Error converting the MoLoRA state dict. Found unexpected key: "{key}". '
            "Please make sure you're loading a checkpoint with the right format. "
        ) from e

    return new_key


def meta_to_tune(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Convert a state dict from Meta's format to torchtune's format. State dicts
    from multiple checkpoint files should be consolidated into a single state dict
    before calling this function.

    Eg of Meta-format state dict can be found in the ``meta-llama/Llama-2-7b``
    repo in HF (https://huggingface.co/meta-llama/Llama-2-7b).

    Args:
        state_dict (dict[str, torch.Tensor]): State dict in Meta's format.

    Returns:
        dict[str, torch.Tensor]: State dict in torchtune's format.
    """
    converted_state_dict = {}
    for key, value in state_dict.items():
        if key not in ["rope.freqs"]:  # Skip loading the position embeddings
            new_key = get_mapped_key(key, _FROM_META)
            converted_state_dict[new_key] = value

    return converted_state_dict


def tune_to_meta(state_dict: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """
    Convert a state dict from torchtune's format to Meta's format. This function
    doesn't handle any sharding or splitting of state dicts. It follows the
    state_dict IN -> state_dict OUT pattern.

    Args:
        state_dict (dict[str, torch.Tensor]): State dict in torchtune's format.

    Returns:
        dict[str, torch.Tensor]: State dict in Meta's format.
    """
    converted_state_dict = {}
    inverted_mapping_dict = {v: k for k, v in _FROM_META.items()}

    for key, value in state_dict.items():
        new_key = get_mapped_key(key, inverted_mapping_dict)
        converted_state_dict[new_key] = value

    return converted_state_dict


def hf_to_tune(
    state_dict: dict[str, torch.Tensor],
    num_heads: int = 32,
    num_kv_heads: int = 32,
    dim: int = 4096,
    head_dim: int = None,
) -> dict[str, torch.Tensor]:
    """
    Convert a state dict from HF's format to torchtune's format. State dicts
    from multiple checkpoint files should be consolidated into a single state dict
    before calling this function.

    Eg of HF-format state dict can be found in the ``meta-llama/Llama-2-7b-hf``
    repo in HF (https://huggingface.co/meta-llama/Llama-2-7b-hf).

    Args:
        state_dict (dict[str, torch.Tensor]): State dict in HF's format.
        num_heads (int): Number of heads in the model.
        num_kv_heads (int): Number of heads in the key/value projection layers.
        dim (int): Dimension of the model.
        head_dim (int): Dimension of the head. If not provided, it will be calculated
            as dim // num_heads.

    Returns:
        dict[str, torch.Tensor]: State dict in torchtune's format.
    """
    converted_state_dict = {}
    if head_dim is None:
        head_dim = dim // num_heads

    def _permute(t, n_heads):
        return (
            t.view(n_heads, 2, head_dim // 2, dim)
            .transpose(1, 2)
            .reshape((head_dim * n_heads), dim)
        )

    for key, value in state_dict.items():
        if "rotary_emb.inv_freq" not in key:  # Skip loading the position embeddings
            new_key = get_mapped_key(key, _FROM_HF)
            if "q_proj" in key:
                value = _permute(value, num_heads)
            elif "k_proj" in key:
                value = _permute(value, num_kv_heads)

            converted_state_dict[new_key] = value
    return converted_state_dict


def tune_to_hf(
    state_dict: dict[str, torch.Tensor],
    num_heads: int = 32,
    num_kv_heads: int = 32,
    dim: int = 4096,
    head_dim: int = None,
):
    """
    Convert a state dict from torchtune's format to HF's format. This function
    doesn't handle any sharding or splitting of state dicts. It follows the
    state_dict IN -> state_dict OUT pattern.

    Args:
        state_dict (dict[str, torch.Tensor]): State dict in torchtune's format.
        num_heads (int): Number of heads in the model.
        num_kv_heads (int): Number of heads in the key/value projection layers.
        dim (int): Dimension of the model.
        head_dim (int): Dimension of model attention heads. Default None.

    Returns:
        dict[str, torch.Tensor]: State dict in HF's format.
    """
    converted_state_dict = {}
    inverted_mapping_dict = {v: k for k, v in _FROM_HF.items()}

    if head_dim is None:
        head_dim = dim // num_heads

    def _permute(t, n_heads):
        return (
            t.view(n_heads, head_dim // 2, 2, dim)
            .transpose(1, 2)
            .reshape((head_dim * n_heads), dim)
        )

    for key, value in state_dict.items():
        new_key = get_mapped_key(key, inverted_mapping_dict)
        if "q_proj" in key:
            value = _permute(value, num_heads)
        elif "k_proj" in key:
            value = _permute(value, num_kv_heads)
        converted_state_dict[new_key] = value

    return converted_state_dict


def molora_tune_to_hf(
    state_dict: dict[str, torch.Tensor],
    adapter_state_dict: dict[str, torch.Tensor],
    num_heads: int = 32,
    num_kv_heads: int = 32,
    dim: int = 4096,
    head_dim: int = None,
):
    """
    Convert MoLoRA weights from torchtune's format to HF's format.
    This function merges base model weights and MoLoRA adapter weights into a single state dict.
    It handles the conversion of MoLoRA components including:
    - Router weights and logit scale
    - Multiple LoRA blocks (A and B matrices for each block)
    
    Args:
        state_dict (dict[str, torch.Tensor]): Base model state dict in torchtune's format.
        adapter_state_dict (dict[str, torch.Tensor]): MoLoRA adapter state dict in torchtune's format.
        num_heads (int): Number of heads in the model.
        num_kv_heads (int): Number of heads in the key/value projection layers.
        dim (int): Dimension of the model.
        head_dim (int): Dimension of the head. If not provided, it will be calculated
            as dim // num_heads.
    
    Returns:
        dict[str, torch.Tensor]: Combined state dict in HF's format with base model and MoLoRA weights.
    
    Example:
        >>> # Convert MoLoRA weights from TorchTune to HF format
        >>> base_dict = {"layers.0.attn.q_proj.weight": torch.randn(4096, 4096)}
        >>> molora_adapter_dict = {
        ...     "layers.0.attn.q_proj.router.weight": torch.randn(4096, 5),
        ...     "layers.0.attn.q_proj.logit_scale": torch.tensor([2.0]),
        ...     "layers.0.attn.q_proj.molora_a.0.weight": torch.randn(4096, 4),
        ...     "layers.0.attn.q_proj.molora_b.0.weight": torch.randn(4, 4096),
        ... }
        >>> combined_dict = molora_tune_to_hf(
        ...     state_dict=base_dict,
        ...     adapter_state_dict=molora_adapter_dict,
        ...     num_heads=32,
        ...     num_kv_heads=32,
        ...     dim=4096
        ... )
    """
    converted_state_dict = {}
    
    if head_dim is None:
        head_dim = dim // num_heads
    
    def _permute_molora_matrix(t, n_heads):
        """Permute MoLoRA B matrices for attention layers."""
        rank = t.shape[-1]
        return (
            t.view(n_heads, head_dim // 2, 2, rank)
            .transpose(1, 2)
            .reshape((head_dim * n_heads), rank)
        )
    
    # First, convert and add base model weights
    # Filter out adapter-related keys from the base model state dict
    adapter_key_filter = lambda x: "lora" in x or "molora" in x or "router" in x or "logit_scale" in x or "magnitude" in x
    base_state_dict = {k: v for k, v in state_dict.items() if not adapter_key_filter(k)}
    
    inverted_mapping_dict = {v: k for k, v in _FROM_HF.items()}
    
    def _permute(t, n_heads):
        return (
            t.view(n_heads, head_dim // 2, 2, dim)
            .transpose(1, 2)
            .reshape((head_dim * n_heads), dim)
        )
    
    for key, value in base_state_dict.items():
        new_key = get_mapped_key(key, inverted_mapping_dict)
        if "q_proj" in key:
            value = _permute(value, num_heads)
        elif "k_proj" in key:
            value = _permute(value, num_kv_heads)
        converted_state_dict[new_key] = value
    
    # Then, process and add MoLoRA adapter weights
    for key, value in adapter_state_dict.items():
        # Convert the key from TorchTune format to HF format
        new_key = get_molora_mapped_key(key, _MOLORA_TUNE_TO_HF)
        
        # Apply permutation for attention B matrices
        if "molora_b" in key:
            if "q_proj" in key:
                value = _permute_molora_matrix(value, num_heads)
            elif "k_proj" in key:
                value = _permute_molora_matrix(value, num_kv_heads)
        
        converted_state_dict[new_key] = value
    
    return converted_state_dict

# Mapping from torchtune LoRA module names to PEFT LoRA module names
_TO_PEFT_KEYS = {
    "lora_a": "lora_A",
    "lora_b": "lora_B",
    "magnitude": "lora_magnitude_vector",
}

# Mapping from torchtune module names to target modules for PEFT adapter config
_TO_PEFT_TARGET_MODULES = {
    "q_proj": "q_proj",
    "k_proj": "k_proj",
    "v_proj": "v_proj",
    "output_proj": "o_proj",
    "w1": "gate_proj",
    "w2": "down_proj",
    "w3": "up_proj",
    "output": "lm_head",
}

# Keys expected in PEFT's adapter_config.json
_PEFT_CONFIG_EXPECTED_KEYS = ["target_modules", "r", "lora_alpha"]


def tune_to_peft_adapter_config(
    adapter_config: dict[str, Any],
    base_model_name_or_path: Optional[str] = None,
):
    if not all([x in adapter_config.keys() for x in _PEFT_CONFIG_EXPECTED_KEYS]):
        raise ValueError(
            f"PEFT adapter config requires {_PEFT_CONFIG_EXPECTED_KEYS}, found {adapter_config.keys()}"
        )

    for k in adapter_config["target_modules"]:
        if k not in _TO_PEFT_TARGET_MODULES:
            raise ValueError(f"Unknown target module {k}")
    adapter_config["target_modules"] = list(
        map(_TO_PEFT_TARGET_MODULES.get, adapter_config["target_modules"])
    )

    # needed for PEFT to load the adapter weights
    if base_model_name_or_path:
        adapter_config["base_model_name_or_path"] = base_model_name_or_path

    return adapter_config


def tune_to_peft_adapter_weights(
    state_dict: dict[str, torch.Tensor],
    num_heads: int = 32,
    num_kv_heads: int = 32,
    dim: int = 4096,
    head_dim: Optional[int] = None,
):
    converted_state_dict = {}
    full_mapping = {}
    # Rather than recreate a separate mapping for LoRA adapter weights, we re-use the
    # _FROM_HF mapping for base model weights. The mapping is adapted to account for:
    # LoRA A matrices, LoRA B matrices and the dora magnitude parameter.
    for peft_key, peft_val in _TO_PEFT_KEYS.items():
        for hf_key, hf_val in _FROM_HF.items():
            if hf_val is None:
                continue

            if peft_key == "magnitude":
                # e.g. attn.q_proj.magnitude -> attn.q_proj.lora_magnitude_vector
                adapter_key = hf_val.replace(".weight", f".{peft_key}")
                adapter_val = hf_key.replace(".weight", f".{peft_val}")
            else:
                # e.g. attn.q_proj.lora_a.weight -> attn.q_proj.lora_A.weight
                adapter_key = hf_val.replace(".weight", f".{peft_key}.weight")
                adapter_val = hf_key.replace(".weight", f".{peft_val}.weight")

            full_mapping.update({adapter_key: adapter_val})

    if head_dim is None:
        head_dim = dim // num_heads

    def _permute_lora_matrix(t, n_heads):
        rank = t.shape[-1]
        return (
            t.view(n_heads, head_dim // 2, 2, rank)
            .transpose(1, 2)
            .reshape((head_dim * n_heads), rank)
        )

    for key, value in state_dict.items():
        new_key = get_mapped_key(key, full_mapping)
        if "q_proj" in new_key and "lora_B" in new_key:
            value = _permute_lora_matrix(value, num_heads)
        elif "k_proj" in new_key and "lora_B" in new_key:
            value = _permute_lora_matrix(value, num_kv_heads)
        converted_state_dict["base_model.model." + new_key] = value
    return converted_state_dict

# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.
import math
from enum import Enum
from typing import Optional, Union

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from torch.distributed.algorithms._checkpoint.checkpoint_wrapper import (
        checkpoint_wrapper, CheckpointImpl) 

from torch import nn

from torchao.dtypes.nf4tensor import linear_nf4, to_nf4
from torchtune.modules.low_precision import _register_nf4_dispatch_ops  # noqa: F401
from torchtune.modules.peft import AdapterModule

class MoLoRALinear(nn.Module, AdapterModule):
    """MoLoRA linear layer as introduced in `<https://arxiv.org/pdf/2402.10073v2>`_.

    MoLoRA extends LoRA by using multiple low-rank approximation blocks and a routing mechanism.
    In a linear layer, instead of :math:`x \\mapsto W_0x` or the single low-rank perturbation in LoRA,
    MoLoRA is defined as :math:`x \\mapsto \\alpha W_0x + \\sum_{i=1}^N \\beta_i B_iA_ix`, where
    :math:`N` is the number of LoRA blocks, and :math:`\\alpha` and :math:`\\beta_i` are
    routing weights determined by :math:`[\\alpha; \\{\\beta_i\\}_{i=1}^N] = \\text{softmax}(W x)`.
    Here :math:`W \\in \\mathbb{R}^{d\\times(N+1)}` is the trainable router parameter that performs
    intra- and inter-modulation between the backbone and the MoLoRA blocks based on the input.

    Args:
        in_dim (int): input dimension
        out_dim (int): output dimension
        rank (int): rank of the low-rank approximation
        alpha (float): scaling factor for the low-rank approximation
        num_blocks (int): number of LoRA blocks
        dropout (float): dropout probability. Default: 0.0
        use_bias (bool): whether to include bias in the original linear layer.
            Default: False
        quantize_base (bool): Whether to quantize base linear weight or not.
            Default: False
        **quantization_kwargs: Keyword arguments to pass to `to_nf4` when quantizing the base linear weight.
            Examples of valid arguments are `block_size` and `scaler_block_size`, which control the granularity of
            weight quantization and scaler quantization respectively. This is only used if `quantize_base` is True.
            Default None

    Raises:
        ValueError: If ``quantize_base`` is False, but quantization kwargs are provided.
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        alpha: float,
        num_blocks: int,
        dropout: float = 0.0,
        use_bias: bool = False,
        quantize_base: bool = False,
        **quantization_kwargs,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.rank = rank
        self.alpha = alpha
        self.num_blocks = num_blocks
        self.use_bias = use_bias
        self._quantize_base = quantize_base
        self.LOGIT_SCALE_INIT = 2.0
        self.router_logits = None
        

        if not self._quantize_base and any([v for v in quantization_kwargs.values()]):
            raise ValueError(
                f"``quantize_base`` is False, but received the following quantization arguments: {quantization_kwargs}"
            )

        self.router = nn.Linear(in_features=in_dim, out_features=num_blocks+1, bias=False)
        self.logit_scale = nn.Parameter(torch.tensor([self.LOGIT_SCALE_INIT]))

        # Setup weight and bias
        linear = nn.Linear(in_features=in_dim, out_features=out_dim, bias=self.use_bias)
        weight = (
            linear.weight
            if not self._quantize_base
            else to_nf4(linear.weight, **quantization_kwargs)
        )
        bias = linear.bias if self.use_bias else None

        # 'self.disabled' is a flag showing whether to turn off LoRA adapters,
        # this can be used in DPO for treating the lora adapters as the policy model
        # and disabling it to treat the base model as the reference model
        self.disabled = False
        self.register_parameter("weight", nn.Parameter(weight))
        self.register_parameter(
            "bias", nn.Parameter(bias) if bias is not None else None
        )
        self.dropout = nn.Dropout(p=dropout) if dropout > 0.0 else nn.Identity()
        self.molora_a = nn.ModuleList([nn.Linear(in_features=in_dim, out_features=rank, bias=False) for _ in range(num_blocks)])
        self.molora_b = nn.ModuleList([nn.Linear(in_features=rank, out_features=out_dim, bias=False) for _ in range(num_blocks)])
        self.merged = False
        self.initialize_parameters()

    def to_empty(
        self, *, device: Optional[Union[str, torch.device, int]], recurse: bool = True
    ):
        for lora_a in self.molora_a:
            lora_a.to_empty(device=device, recurse=recurse)
        for lora_b in self.molora_b:
            lora_b.to_empty(device=device, recurse=recurse)

        self.router.to_empty(device=device, recurse=recurse)
        self.logit_scale = nn.Parameter(torch.empty_like(self.logit_scale, device=device))

    def initialize_parameters(self):
        # Initialize as in
        # https://github.com/microsoft/LoRA/blob/4c0333854cb905966f8cc4e9a74068c1e507c7b7/loralib/layers.py#L119
        for lora_a in self.molora_a:
            _lora_a_init_params(lora_a)
        for lora_b in self.molora_b:
            _lora_b_init_params(lora_b)
        
        nn.init.xavier_uniform_(self.router.weight)
        nn.init.constant_(self.logit_scale, self.LOGIT_SCALE_INIT)

    def adapter_params(self) -> list[str]:
        """
        Return a list of strings corresponding to the names of the ``nn.Parameter`` s in
        the model coming from the adapter.

        For MoLoRA this means all molora_a[i].weight and molora_b[i].weight parameters 
        for each LoRA block.
        """
        # NOTE: this function has to be updated if the names of molora_a/molora_b
        # in this module change.
        adapter_params = ["router.weight", "logit_scale"]
        for i in range(self.num_blocks):
            adapter_params.append(f"molora_a.{i}.weight")
            adapter_params.append(f"molora_b.{i}.weight")
        
        return adapter_params

    def _compute_router_logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.router(x) * self.logit_scale.squeeze().exp()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input tensor with shape ``(..., in_dim)``

        Returns:
            torch.Tensor: output tensor with shape ``(..., out_dim)``

        """
        # ═════════════ Base projection ══════════════
        if self._quantize_base:
            out = linear_nf4(input=x, weight=self.weight)
            if self.use_bias:
                out = out + self.bias
        else:
            out = F.linear(x, self.weight, self.bias)

        if self.disabled:
            return out                                   # MoLoRA turned off

        # ── router ───────────────────────────────────
        router_logits = self._compute_router_logits(x)   # *not* checkpointed
        self.router_logits = router_logits               # keep for KL loss
        router_weights = F.softmax(router_logits, dim=-1)

        # router_alpha = router_weights[..., 0].unsqueeze(-1)
        # out = router_alpha * out                         # α · W₀x

        # Everything past this line is memory-heavy  ──► checkpoint it
        dropout_x   = self.dropout(x)
        lora_scale  = self.alpha / self.rank
        # router_beta = router_weights[..., 1:]            # (..., N)

        # -------- helper that does the MoLoRA work ----------
        def _molora_path(inputs, router_weights):
            """
            inputs: dropout_x          (..., in_dim)
            betas : router_beta        (..., N)

            returns: sum_i βᵢ Bᵢ Aᵢ x  (..., out_dim)
            """
            molora_sum = torch.zeros_like(out)           # same shape/dtype/device
            for i in range(self.num_blocks):
                a = self.molora_a[i](inputs)             # (...,  r)
                b = self.molora_b[i](a)                  # (..., out_dim)
                molora_sum.add_(lora_scale * router_weights[..., i+1:i+2] * b)
            return molora_sum

        # • Re-entrant checkpoint version:
        molora_out = checkpoint(_molora_path, dropout_x, router_weights)

        # • Non-re-entrant variant (usually even leaner in memory):
        # wrapped_path = checkpoint_wrapper(_molora_path,
        #                                   checkpoint_impl=CheckpointImpl.NO_REENTRANT)
        # molora_out   = wrapped_path(dropout_x, router_weights)

        return out + molora_out
        ###############################################
        if self._quantize_base:
            out = linear_nf4(input=x, weight=self.weight)
            if self.use_bias:
                out = out + self.bias
        else:
            out = F.linear(x, self.weight, self.bias)
        if self.disabled:
            return out

        router_logits = checkpoint(self._compute_router_logits, x)
        self.router_logits = router_logits
        router_weights = F.softmax(router_logits, dim=-1)
        # router_weights = F.softmax(self.router(x) * self.logit_scale.squeeze().exp(), dim=-1)
        
        router_alpha = router_weights[..., 0].unsqueeze(-1)
        out = router_alpha * out

        dropout_x = self.dropout(x)

        # molora_out = torch.zeros_like(out)
        lora_scale = self.alpha / self.rank
        router_beta = router_weights[..., 1:]

        for i in range(self.num_blocks):
            # molora_a_out = self.molora_a[i](dropout_x)
            # molora_b_out = self.molora_b[i](molora_a_out)
            # molora_b_out.mul_(router_beta[..., i:i+1])
            # molora_b_out.mul_(lora_scale)
            # out.add_(molora_b_out)

            b = self.molora_b[i]( self.molora_a[i](dropout_x) )
            out.add_(b.mul_(router_beta[..., i:i+1]).mul_(lora_scale))
            # out = out + lora_scale * router_beta[..., i:i+1] * molora_b_out
        return out# + molora_out

        # molora_a_out = torch.stack([self.molora_a[i](dropout_x) for i in range(self.num_blocks)], dim=0)
        # molora_b_out = torch.stack([self.molora_b[i](molora_a_out[i]) for i in range(self.num_blocks)], dim=0)

        # lora_scale = self.alpha / self.rank
        # router_beta = router_weights[..., 1:]
        # router_beta = torch.movedim(router_beta, -1, 0).unsqueeze(-1)

        # molora_out = (lora_scale * router_beta * molora_b_out).sum(dim=0)
        # return out + molora_out

    # def set_router_weights(self, router_weights: torch.Tensor, inference_mode: bool = False):
    #     self.router_weights = F.softmax(router_weights, dim=-1)
    #     if inference_mode:
    #         self.router_weights[..., 0] = 1.0
        # print("router weights set to", router_weights)


# class MoLoRARouter(nn.Module, AdapterModule):
#     def __init__(self, in_dim: int, num_blocks: int):
#         super().__init__()
#         self.num_blocks = num_blocks
#         self.router = nn.Linear(in_features=in_dim, out_features=num_blocks+1, bias=False)
#         self.LOGIT_SCALE_INIT = 5.0
#         self.logit_scale = nn.Parameter(torch.tensor([self.LOGIT_SCALE_INIT]))

#     def to_empty(
#         self, *, device: Optional[Union[str, torch.device, int]], recurse: bool = True
#     ):
#         self.router.to_empty(device=device, recurse=recurse)
#         self.logit_scale = nn.Parameter(torch.empty_like(self.logit_scale, device=device))

#     def initialize_parameters(self):
#         nn.init.xavier_uniform_(self.router.weight)
#         nn.init.constant_(self.logit_scale, self.LOGIT_SCALE_INIT)

#         # alpha = 0.9 # target backbone activation
#         # with torch.no_grad():
#         #     self.router.weight[:, 0] = math.log((alpha * self.num_blocks) / (1 - alpha))

#         # print("self.router.weight", self.router.weight)

#     def adapter_params(self) -> list[str]:
#         """
#         Return a list of strings corresponding to the names of the ``nn.Parameter`` s in
#         the model coming from the adapter.

#         For MoLoRA this means router.weight
#         """
#         return ["router.weight", "logit_scale"]

#     def forward(self, x: torch.Tensor, return_logits: bool = True) -> torch.Tensor:
#         """
#         Args:
#             x (torch.Tensor): input tensor with shape ``(..., in_dim)``

#         Returns:
#             torch.Tensor: output tensor with shape ``(..., num_blocks+1)``

#         """
#         # print(self.router(x[0,:5,:]))
#         # print(self.logit_scale)
#         logits = self.router(x) * self.logit_scale.squeeze().exp()
#         with torch.no_grad():
#             softmax_weights = F.softmax(logits, dim=-1)
#             # print("backbone weight:", softmax_weights.mean(dim=1)[:,0])
#             # print(F.softmax(logits[0,:10,:], dim=-1))
#         if return_logits:
#             return logits
#         out = F.softmax(logits, dim=-1)
#         return out


class QATMoLoRALinear(MoLoRALinear):
    """
    MoLoRA linear layer with quantization-aware training (QAT) applied to the
    activations and/or weights before the low rank adapters.

    QAT leverages fake quantization to simulate the quantization numerics during
    training without actually casting the data to lower precision. This class
    combines MoLoRA with QAT to improve the final quantized accuracy during inference
    while reducing the memory required during training.

    Args:
        in_dim (int): input dimension
        out_dim (int): output dimension
        rank (int): rank of the low-rank approximation
        alpha (float): scaling factor for the low-rank approximation
        dropout (float): dropout probability. Default: 0.0
        activation_qat_config (Optional[FakeQuantizeConfig]): config for specifying
            how input activations will be fake quantized, defaults to None
        weight_qat_config (Optional[FakeQuantizeConfig]): config for specifying
            how weights will be fake quantized, defaults to None

    Raises:
        ValueError: If `in_dim` is not divisible by weight `group_size`

    Example usage::

        activation_qat_config = FakeQuantizeConfig(
            dtype=torch.int8,
            granularity="per_token",
            is_symmetric=False,
        )
        weight_qat_config = FakeQuantizeConfig(
            dtype=torch.int4,
            group_size=8,
            is_symmetric=True,
        )
        qat_molora_linear = QATMoLoRALinear(
            in_dim=512,
            out_dim=1024,
            rank=8,
            alpha=16,
            num_blocks=4,
            dropout=0.0,
            activation_qat_config=activation_qat_config,
            weight_qat_config=weight_qat_config,
        )
        qat_molora_linear(torch.randn(512))
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        rank: int,
        alpha: float,
        num_blocks: int,
        dropout: float = 0.0,
        # fake quantize configs
        # TODO: make the types Optional[FakeQuantizeConfig] once we
        # support torchao 0.7+ by default
        activation_qat_config: Optional["FakeQuantizeConfig"] = None,
        weight_qat_config: Optional["FakeQuantizeConfig"] = None,
    ):
        super().__init__(
            in_dim,
            out_dim,
            rank,
            alpha,
            num_blocks,
            dropout,
            use_bias=False,
            quantize_base=False,
        )

        try:
            from torchao.quantization.qat.api import FakeQuantizeConfig
            from torchao.quantization.qat.fake_quantizer import FakeQuantizer
        except ImportError as err:
            raise ValueError(
                "QATMoLoRALinear is only compatible with torchao 0.7+"
            ) from err

        # initialize activation fake quantizer
        if activation_qat_config is not None:
            assert isinstance(activation_qat_config, FakeQuantizeConfig)
            self.activation_fake_quantizer = FakeQuantizer(activation_qat_config)
        else:
            self.activation_fake_quantizer = nn.Identity()

        # initialize weight fake quantizer
        if weight_qat_config is not None:
            assert isinstance(weight_qat_config, FakeQuantizeConfig)
            group_size = weight_qat_config.group_size
            if group_size is not None and in_dim % group_size != 0:
                raise ValueError(
                    "in_dim (%s) must be divisible by group_size (%s)"
                    % (in_dim, group_size)
                )
            self.weight_fake_quantizer = FakeQuantizer(weight_qat_config)
        else:
            self.weight_fake_quantizer = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x (torch.Tensor): input tensor with shape ``(..., in_dim)``

        Returns:
            torch.Tensor: output tensor with shape ``(..., out_dim)``

        """
        _x = self.activation_fake_quantizer(x)
        w = self.weight_fake_quantizer(self.weight)
        out = F.linear(_x, w)
        if self.disabled:
            return out
        
        if self.router_weights is None:
            router_weights = torch.zeros(x.shape[0], self.num_blocks+1, device=x.device)
            router_weights[:, 0] = 1.0
        else:
            router_weights = self.router_weights
        
        router_alpha = router_weights[:, 0].reshape(-1, *([1] * (out.dim() - 1)))
        out = router_alpha * out

        dropout_x = self.dropout(x)

        molora_a_out = torch.stack([self.molora_a[i](dropout_x) for i in range(self.num_blocks)], dim=0)
        molora_b_out = torch.stack([self.molora_b[i](molora_a_out[i]) for i in range(self.num_blocks)], dim=0)

        lora_scale = self.alpha / self.rank
        router_beta = router_weights[:, 1:].T.unsqueeze(-1)

        while router_beta.dim() < molora_b_out.dim():
            router_beta = router_beta.unsqueeze(-1)
        router_beta = router_beta.expand_as(molora_b_out)
        molora_out = (lora_scale * router_beta * molora_b_out).sum(dim=0)
        return out + molora_out

    @classmethod
    def from_molora_linear(
        cls,
        molora_linear: MoLoRALinear,
        # TODO: make the types Optional[FakeQuantizeConfig] once we
        # support torchao 0.7+ by default
        activation_qat_config: Optional["FakeQuantizeConfig"] = None,
        weight_qat_config: Optional["FakeQuantizeConfig"] = None,
    ) -> "QATMoLoRALinear":
        """
        Create a `QATMoLoRALinear` from an existing `MoLoRALinear`,
        preserving the weights and adapters.
        """
        if molora_linear.bias is not None:
            ValueError("Bias is not supported in QAT + MoLoRA yet")
        if molora_linear._quantize_base:
            ValueError("quantize_base is not compatible with QAT + MoLoRA")
        if isinstance(molora_linear.dropout, nn.Dropout):
            dropout = molora_linear.dropout.p
        else:
            dropout = 0.0
        new_linear = cls(
            molora_linear.in_dim,
            molora_linear.out_dim,
            molora_linear.rank,
            molora_linear.alpha,
            molora_linear.num_blocks,
            dropout,
            activation_qat_config,
            weight_qat_config,
        )
        # In distributed training, the model may be instantiated
        # on the meta device, in which case there is no need to
        # copy the weights, and doing so will result in an error
        if molora_linear.weight.device != torch.device("meta"):
            new_linear.weight = molora_linear.weight
        for i in range(molora_linear.num_blocks):
            if molora_linear.molora_a[i].weight.device != torch.device("meta"):
                new_linear.molora_a[i].weight = molora_linear.molora_a[i].weight
            if molora_linear.molora_b[i].weight.device != torch.device("meta"):
                new_linear.molora_b[i].weight = molora_linear.molora_b[i].weight
        return new_linear


def _lora_a_init_params(x: nn.Linear) -> None:
    """
    Initialize LoRA A weight to Kaiming uniform.
    """
    nn.init.kaiming_uniform_(x.weight, a=math.sqrt(5))


def _lora_b_init_params(x: nn.Linear) -> None:
    """
    Initialize LoRA B weight to zeros.
    """
    nn.init.zeros_(x.weight)

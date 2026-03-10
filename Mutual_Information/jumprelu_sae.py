from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
import torch
from torch import nn
from typing_extensions import override

from sae_lens.saes.sae import (
    SAE,
    SAEConfig,
    TrainCoefficientConfig,
    TrainingSAE,
    TrainingSAEConfig,
    TrainStepInput,
)

# =========================
# Utils
# =========================

def rectangle(x: torch.Tensor) -> torch.Tensor:
    return ((x > -0.5) & (x < 0.5)).to(x)


class Step(torch.autograd.Function):
    @staticmethod
    def forward(x, threshold, bandwidth):
        return (x > threshold).to(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, threshold, bandwidth = inputs
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        threshold_grad = torch.sum(
            -(1.0 / bandwidth)
            * rectangle((x - threshold) / bandwidth)
            * grad_output,
            dim=0,
        )
        return None, threshold_grad, None


class JumpReLU(torch.autograd.Function):
    @staticmethod
    def forward(x, threshold, bandwidth):
        return (x * (x > threshold)).to(x)

    @staticmethod
    def setup_context(ctx, inputs, output):
        x, threshold, bandwidth = inputs
        ctx.save_for_backward(x, threshold)
        ctx.bandwidth = bandwidth

    @staticmethod
    def backward(ctx, grad_output):
        x, threshold = ctx.saved_tensors
        bandwidth = ctx.bandwidth
        x_grad = (x > threshold) * grad_output
        threshold_grad = torch.sum(
            -(threshold / bandwidth)
            * rectangle((x - threshold) / bandwidth)
            * grad_output,
            dim=0,
        )
        return x_grad, threshold_grad, None


# =========================
# JumpReLU SAE (Inference)
# =========================

@dataclass
class JumpReLUSAEConfig(SAEConfig):
    @override
    @classmethod
    def architecture(cls) -> str:
        return "jumprelu"


class JumpReLUSAE(SAE[JumpReLUSAEConfig]):
    """
    Inference-only JumpReLU SAE.

    Interface guarantees:
      - pre_acts(x) == ReLU(Wx + b)
      - encode(x)   == JumpReLU sparse features
      - num_latents available (compatibility)
    """

    b_enc: nn.Parameter
    threshold: nn.Parameter

    def __init__(self, cfg: JumpReLUSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)

    @override
    def initialize_weights(self) -> None:
        super().initialize_weights()
        self.b_enc = nn.Parameter(
            torch.zeros(self.cfg.d_sae, dtype=self.dtype, device=self.device)
        )
        self.threshold = nn.Parameter(
            torch.zeros(self.cfg.d_sae, dtype=self.dtype, device=self.device)
        )

    # =========================
    # Eleuther-compatible API
    # =========================

    @torch.no_grad()
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """
        Eleuther-compatible pre_acts:
        ReLU(W_enc @ process_sae_in(x) + b_enc)
        """
        sae_in = self.process_sae_in(x)
        hidden_pre = sae_in @ self.W_enc + self.b_enc
        return self.activation_fn(hidden_pre)

    @property
    def num_latents(self) -> int:
        """
        Compatibility alias required by spare / generation pipeline.
        """
        return self.cfg.d_sae

    # =========================
    # Sparse encode / decode
    # =========================

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        hidden_pre = self.hook_sae_acts_pre(sae_in @ self.W_enc + self.b_enc)

        base_acts = self.activation_fn(hidden_pre)
        mask = (hidden_pre > self.threshold).to(base_acts.dtype)

        return self.hook_sae_acts_post(base_acts * mask)

    def decode(self, feature_acts: torch.Tensor) -> torch.Tensor:
        sae_out = feature_acts @ self.W_dec + self.b_dec
        sae_out = self.hook_sae_recons(sae_out)
        sae_out = self.run_time_activation_norm_fn_out(sae_out)
        return self.reshape_fn_out(sae_out, self.d_head)


# =========================
# JumpReLU SAE (Training)
# =========================

@dataclass
class JumpReLUTrainingSAEConfig(TrainingSAEConfig):
    jumprelu_init_threshold: float = 0.01
    jumprelu_bandwidth: float = 0.05
    jumprelu_sparsity_loss_mode: Literal["step", "tanh"] = "step"
    l0_coefficient: float = 1.0
    l0_warm_up_steps: int = 0
    pre_act_loss_coefficient: float | None = None
    jumprelu_tanh_scale: float = 4.0

    @override
    @classmethod
    def architecture(cls) -> str:
        return "jumprelu"


class JumpReLUTrainingSAE(TrainingSAE[JumpReLUTrainingSAEConfig]):
    """
    Training JumpReLU SAE with explicit:
      - hidden_pre
      - pre_acts (Eleuther-aligned)
      - encode (JumpReLU sparse)
    """

    b_enc: nn.Parameter
    log_threshold: nn.Parameter

    def __init__(self, cfg: JumpReLUTrainingSAEConfig, use_error_term: bool = False):
        super().__init__(cfg, use_error_term)
        self.bandwidth = cfg.jumprelu_bandwidth
        self.log_threshold = nn.Parameter(
            torch.ones(self.cfg.d_sae, dtype=self.dtype, device=self.device)
            * np.log(cfg.jumprelu_init_threshold)
        )

    @override
    def initialize_weights(self) -> None:
        super().initialize_weights()
        self.b_enc = nn.Parameter(
            torch.zeros(self.cfg.d_sae, dtype=self.dtype, device=self.device)
        )

    @property
    def threshold(self) -> torch.Tensor:
        return torch.exp(self.log_threshold)

    # =========================
    # Shared encoder core
    # =========================

    def _hidden_pre(self, x: torch.Tensor) -> torch.Tensor:
        sae_in = self.process_sae_in(x)
        return sae_in @ self.W_enc + self.b_enc

    @torch.no_grad()
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """
        EXACTLY matches Eleuther Sae.pre_acts
        """
        return self.activation_fn(self._hidden_pre(x))

    # =========================
    # Sparse encode
    # =========================

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        hidden_pre = self.hook_sae_acts_pre(self._hidden_pre(x))
        base_acts = self.activation_fn(hidden_pre)
        mask = (hidden_pre > self.threshold).to(base_acts.dtype)
        return self.hook_sae_acts_post(base_acts * mask)

    # =========================
    # Training API
    # =========================

    def encode_with_hidden_pre(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        hidden_pre = self._hidden_pre(x)
        feature_acts = JumpReLU.apply(hidden_pre, self.threshold, self.bandwidth)
        return feature_acts, hidden_pre  # type: ignore

    @override
    def calculate_aux_loss(
        self,
        step_input: TrainStepInput,
        feature_acts: torch.Tensor,
        hidden_pre: torch.Tensor,
        sae_out: torch.Tensor,
    ) -> dict[str, torch.Tensor]:

        threshold = self.threshold
        W_dec_norm = self.W_dec.norm(dim=1)

        if self.cfg.jumprelu_sparsity_loss_mode == "step":
            l0 = Step.apply(hidden_pre, threshold, self.bandwidth).sum(dim=-1)
            l0_loss = (step_input.coefficients["l0"] * l0).mean()
        else:
            per_item_l0 = torch.tanh(
                self.cfg.jumprelu_tanh_scale * feature_acts * W_dec_norm
            ).sum(dim=-1)
            l0_loss = (step_input.coefficients["l0"] * per_item_l0).mean()

        losses = {"l0_loss": l0_loss}

        if self.cfg.pre_act_loss_coefficient is not None:
            losses["pre_act_loss"] = (
                (threshold - hidden_pre).relu() * W_dec_norm
            ).sum(dim=-1).mean() * self.cfg.pre_act_loss_coefficient

        return losses
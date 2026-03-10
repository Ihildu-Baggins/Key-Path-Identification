import os
import json
from fnmatch import fnmatch
from pathlib import Path
from typing import NamedTuple, Optional, Union

import torch
from huggingface_hub import snapshot_download
from huggingface_hub.errors import LocalEntryNotFoundError

try:
    import einops
except ModuleNotFoundError:  # pragma: no cover
    def _einsum(*tensors, pattern: str):
        # Minimal replacement for `einops.einsum(t1, t2, "a b, a b -> a")`
        lhs, rhs = (s.strip() for s in pattern.split("->"))
        inputs = [s.strip() for s in lhs.split(",")]
        axis_names: list[str] = []
        for inp in inputs:
            axis_names.extend([a for a in inp.split(" ") if a])
        if rhs:
            axis_names.extend([a for a in rhs.split(" ") if a])
        unique_axes = []
        for a in axis_names:
            if a not in unique_axes:
                unique_axes.append(a)
        letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
        if len(unique_axes) > len(letters):
            raise ValueError("Too many axes for fallback einsum.")
        mapping = {a: letters[i] for i, a in enumerate(unique_axes)}
        eq_inputs = ["".join(mapping[a] for a in inp.split(" ") if a) for inp in inputs]
        eq_rhs = "".join(mapping[a] for a in rhs.split(" ") if a)
        equation = f"{','.join(eq_inputs)}->{eq_rhs}"
        return torch.einsum(equation, *tensors)

    class _EinopsCompat:
        @staticmethod
        def einsum(*tensors_and_pattern):
            *tensors, pattern = tensors_and_pattern
            return _einsum(*tensors, pattern=pattern)

    einops = _EinopsCompat()

try:
    from natsort import natsorted
except ModuleNotFoundError:  # pragma: no cover
    def natsorted(iterable, key=None):
        return sorted(iterable, key=key)
from safetensors.torch import load_model, save_model
from torch import Tensor, nn

from .config import SaeConfig
from .utils import decoder_impl


class EncoderOutput(NamedTuple):
    top_acts: Tensor
    """Activations of the top-k latents."""

    top_indices: Tensor
    """Indices of the top-k features."""


class ForwardOutput(NamedTuple):
    sae_out: Tensor

    latent_acts: Tensor
    """Activations of the top-k latents."""

    latent_indices: Tensor
    """Indices of the top-k features."""

    fvu: Tensor
    """Fraction of variance unexplained."""

    auxk_loss: Tensor
    """AuxK loss, if applicable."""

    multi_topk_fvu: Tensor
    """Multi-TopK FVU, if applicable."""


class Sae(nn.Module):
    def __init__(
            self,
            d_in: int,
            cfg: SaeConfig,
            device: Union[str, torch.device] = "cpu",
            dtype: Union[torch.dtype, None] = None,
            *,
            decoder: bool = True,
    ):
        super().__init__()
        self.cfg = cfg
        self.d_in = d_in
        self.num_latents = cfg.num_latents or d_in * cfg.expansion_factor

        self.encoder = nn.Linear(d_in, self.num_latents, device=device, dtype=dtype)
        self.encoder.bias.data.zero_()

        self.W_dec = nn.Parameter(self.encoder.weight.data.clone()) if decoder else None
        if decoder and self.cfg.normalize_decoder:
            self.set_decoder_norm_to_unit_norm()

        self.b_dec = nn.Parameter(torch.zeros(d_in, dtype=dtype, device=device))

    @staticmethod
    def load_many(
            name: str,
            local: bool = False,
            layers: Union[list[str], None] = None,
            device: Union[str, torch.device] = "cpu",
            *,
            decoder: bool = True,
            pattern: Union[str, None] = None,
            local_files_only: Optional[bool] = None,
    ) -> dict[str, "Sae"]:
        """Load SAEs for multiple hookpoints on a single model and dataset."""
        pattern = pattern + "/*" if pattern is not None else None
        if local_files_only is None:
            local_files_only = os.environ.get("HF_HUB_OFFLINE", "").lower() in {
                "1",
                "true",
                "yes",
            }
        if local:
            repo_path = Path(name)
        else:
            try:
                repo_path = Path(
                    snapshot_download(
                        name,
                        allow_patterns=pattern,
                        local_files_only=local_files_only,
                    )
                )
            except Exception:
                repo_path = Path(
                    snapshot_download(
                        name,
                        allow_patterns=pattern,
                        local_files_only=True,
                    )
                )

        if layers is not None:
            return {
                layer: Sae.load_from_disk(repo_path / layer, device=device, decoder=decoder)
                for layer in natsorted(layers)
            }
        files = [
            f
            for f in repo_path.iterdir()
            if f.is_dir() and (pattern is None or fnmatch(f.name, pattern))
        ]
        return {
            f.name: Sae.load_from_disk(f, device=device, decoder=decoder)
            for f in natsorted(files, key=lambda f: f.name)
        }

    @staticmethod
    def load_from_hub(
            name: str,
            hookpoint: Union[str, None] = None,
            device: Union[str, torch.device] = "cpu",
            *,
            decoder: bool = True,
            local_files_only: Optional[bool] = None,
    ) -> "Sae":
        if local_files_only is None:
            local_files_only = os.environ.get("HF_HUB_OFFLINE", "").lower() in {
                "1",
                "true",
                "yes",
            }
        # Download from the HuggingFace Hub
        allow_patterns = f"{hookpoint}/*" if hookpoint is not None else None
        try:
            repo_path = Path(
                snapshot_download(
                    name,
                    allow_patterns=allow_patterns,
                    local_files_only=local_files_only,
                )
            )
        except Exception as e:
            # If the network is unavailable, fall back to local cache if present.
            try:
                repo_path = Path(
                    snapshot_download(
                        name,
                        allow_patterns=allow_patterns,
                        local_files_only=True,
                    )
                )
            except LocalEntryNotFoundError:
                raise e
        if hookpoint is not None:
            repo_path = repo_path / hookpoint

        # Validate expected checkpoint layout early (more actionable than failing in `load_from_disk`).
        expected_cfg = repo_path / "cfg.json"
        expected_weights = repo_path / "sae.safetensors"
        if hookpoint is not None:
            if not expected_cfg.exists() or not expected_weights.exists():
                missing = []
                if not expected_cfg.exists():
                    missing.append("cfg.json")
                if not expected_weights.exists():
                    missing.append("sae.safetensors")
                raise FileNotFoundError(
                    f"Missing {', '.join(missing)} under {repo_path}. "
                    f"This loader expects a layout like `{hookpoint}/cfg.json` and `{hookpoint}/sae.safetensors`. "
                    f"If the repo uses `hyperparams.json`/`checkpoints/` (or another format), it is incompatible "
                    f"with `spare.sae.Sae.load_from_hub`."
                )
        # No layer specified, and there are multiple layers
        elif not expected_cfg.exists():
            raise FileNotFoundError("No config file found; try specifying a layer.")

        return Sae.load_from_disk(repo_path, device=device, decoder=decoder)

    @staticmethod
    def load_from_disk(
            path: Union[Path, str],
            device: Union[str, torch.device] = "cpu",
            *,
            decoder: bool = True,
    ) -> "Sae":
        path = Path(path)

        with open(path / "cfg.json", "r") as f:
            cfg_dict = json.load(f)
            d_in = cfg_dict.pop("d_in")
            cfg = SaeConfig.from_dict(cfg_dict, drop_extra_fields=True)

        sae = Sae(d_in, cfg, device=device, decoder=decoder)
        load_model(
            model=sae,
            filename=str(path / "sae.safetensors"),
            # device=str(device),
            # TODO: Maybe be more fine-grained about this in the future?
            strict=decoder,
        )
        return sae.to(device)

    def save_to_disk(self, path: Union[Path, str]):
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)

        save_model(self, str(path / "sae.safetensors"))
        with open(path / "cfg.json", "w") as f:
            json.dump(
                {
                    **self.cfg.to_dict(),
                    "d_in": self.d_in,
                },
                f,
            )

    @property
    def device(self):
        return self.encoder.weight.device

    @property
    def dtype(self):
        return self.encoder.weight.dtype

    def pre_acts(self, x: Tensor) -> Tensor:
        # Remove decoder bias as per Anthropic
        sae_in = x.to(self.dtype) - self.b_dec
        out = self.encoder(sae_in)

        # Optional JumpReLU-style thresholding (scalar). Some SAE checkpoints store a
        # fixed threshold in metadata rather than as a learned parameter.
        relu_threshold = getattr(self, "relu_threshold", 0.0)
        if relu_threshold:
            out = out - out.new_tensor(float(relu_threshold))

        return nn.functional.relu(out)

    def select_topk(self, latents: Tensor) -> EncoderOutput:
        """Select the top-k latents."""
        return EncoderOutput(*latents.topk(self.cfg.k, sorted=False))

    def encode(self, x: Tensor) -> EncoderOutput:
        """Encode the input and select the top-k latents."""
        return self.select_topk(self.pre_acts(x))

    def select_topk_sorted(self, latents: Tensor) -> EncoderOutput:
        """Select the top-k latents."""
        return EncoderOutput(*latents.topk(self.cfg.k, sorted=True))

    def encode_sorted(self, x: Tensor) -> EncoderOutput:
        return self.select_topk_sorted(self.pre_acts(x))

    def encode_select_indices(self, x: Tensor, indices: Tensor) -> Tensor:
        return self.pre_acts(x)[indices]

    def decode(self, top_acts: Tensor, top_indices: Tensor) -> Tensor:
        assert self.W_dec is not None, "Decoder weight was not initialized."

        y = decoder_impl(top_indices, top_acts.to(self.dtype), self.W_dec.mT)
        return y + self.b_dec

    def forward(self, x: Tensor, dead_mask: Union[Tensor, None] = None) -> ForwardOutput:
        pre_acts = self.pre_acts(x)

        # Decode and compute residual
        top_acts, top_indices = self.select_topk(pre_acts)
        sae_out = self.decode(top_acts, top_indices)
        e = sae_out - x

        # Used as a denominator for putting everything on a reasonable scale
        total_variance = (x - x.mean(0)).pow(2).sum()

        # Second decoder pass for AuxK loss
        if dead_mask is not None and (num_dead := int(dead_mask.sum())) > 0:
            # Heuristic from Appendix B.1 in the paper
            k_aux = x.shape[-1] // 2

            # Reduce the scale of the loss if there are a small number of dead latents
            scale = min(num_dead / k_aux, 1.0)
            k_aux = min(k_aux, num_dead)

            # Don't include living latents in this loss
            auxk_latents = torch.where(dead_mask[None], pre_acts, -torch.inf)

            # Top-k dead latents
            auxk_acts, auxk_indices = auxk_latents.topk(k_aux, sorted=False)

            # Encourage the top ~50% of dead latents to predict the residual of the
            # top k living latents
            e_hat = self.decode(auxk_acts, auxk_indices)
            auxk_loss = (e_hat - e).pow(2).sum()
            auxk_loss = scale * auxk_loss / total_variance
        else:
            auxk_loss = sae_out.new_tensor(0.0)

        l2_loss = e.pow(2).sum()
        fvu = l2_loss / total_variance

        if self.cfg.multi_topk:
            top_acts, top_indices = pre_acts.topk(4 * self.cfg.k, sorted=False)
            sae_out = self.decode(top_acts, top_indices)

            multi_topk_fvu = (sae_out - x).pow(2).sum() / total_variance
        else:
            multi_topk_fvu = sae_out.new_tensor(0.0)

        return ForwardOutput(
            sae_out,
            top_acts,
            top_indices,
            fvu,
            auxk_loss,
            multi_topk_fvu,
        )

    @torch.no_grad()
    def set_decoder_norm_to_unit_norm(self):
        assert self.W_dec is not None, "Decoder weight was not initialized."

        eps = torch.finfo(self.W_dec.dtype).eps
        norm = torch.norm(self.W_dec.data, dim=1, keepdim=True)
        self.W_dec.data /= norm + eps

    @torch.no_grad()
    def remove_gradient_parallel_to_decoder_directions(self):
        assert self.W_dec is not None, "Decoder weight was not initialized."
        assert self.W_dec.grad is not None  # keep pyright happy

        parallel_component = einops.einsum(
            self.W_dec.grad,
            self.W_dec.data,
            "d_sae d_in, d_sae d_in -> d_sae",
        )
        self.W_dec.grad -= einops.einsum(
            parallel_component,
            self.W_dec.data,
            "d_sae, d_sae d_in -> d_sae d_in",
        )

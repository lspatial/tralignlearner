from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import logging
from typing import Iterable, List, Optional, Sequence

import torch
import torch.nn as nn

from .projection_mconvres import ResidualConvProjection

logger = logging.getLogger(__name__)


class IAFT2Base(nn.Module):
    """
    Model-agnostic Input-Aligned Fine-Tuning (IAFT) wrapper for adapting pretrained
    vision or segmentation backbones to heterogeneous remote sensing inputs.

    This module prepends a configurable front-end input alignment stage before the
    target backbone (`self.backbone`) to mitigate covariate shift, band-count
    mismatches, and limited spatial inductive bias:
      - `None` (vanilla): Pass-through (with optional 1-to-3 channel repeat).
      - `'conv2d'`: Standard 2D convolution projection (`kernel_size` with `padding=kernel_size // 2`).
      - `'linear'`: Pixel-wise linear channel projection (`oinchannel -> input_channels`).
      - `'mconvres'`: Multi-Residual Convolutional Block (`ResidualConvProjection`) for
        nonlinear spectral-spatial alignment and optional residual shortcut routing.

    Attributes:
        backbone (nn.Module): Underlying vision/segmentation model being adapted.
        input_channels (int): Target channel count expected by `backbone`.
        oinchannel (Optional[int]): Input channel count of the raw target imagery.
        inalignway (Optional[str]): Selected input alignment strategy.
        inalign (Optional[nn.Module]): Instantiated input alignment module.
        num_classes (int): Number of target output classes.
        linear_probe (bool): Whether linear-probe parameter grouping is enabled.
        shortcut (bool): Whether to apply residual shortcut addition when enabled.
        decoder_keys (List[str]): Substring keys identifying decoder/head parameters.
        head_keys (List[str]): Substring keys identifying final head/classifier parameters.
    """

    def __init__(
        self,
        input_channels: int = 3,
        model: Optional[nn.Module] = None,
        num_classes: int = 1,
        inalignway: Optional[str] = None,
        kernel_size: int = 3,
        npreslayer: int = 1,
        basechannel: int = 3,
        oinchannel: Optional[int] = None,
        linear2prb: bool = False,
        shortcut: bool = False,
        growth_factor: int = 2,
        decoder_keys: Optional[Sequence[str]] = None,
        head_keys: Optional[Sequence[str]] = None,
    ):
        """
        Initialize the model-agnostic IAFT wrapper.

        Args:
            input_channels (int): Channel count expected by the backbone (default: 3).
            model (nn.Module, optional): Pretrained or randomly initialized backbone model.
            num_classes (int): Number of output classes/channels (default: 1).
            inalignway (str, optional): Alignment mode: `None`, `'conv2d'`, `'linear'`,
                or `'mconvres'`.
            kernel_size (int): Kernel size for `'conv2d'` and `'mconvres'` (default: 3).
            npreslayer (int): Number of residual blocks in `'mconvres'` (default: 1).
            basechannel (int): Base channel width for `'mconvres'` (default: 3).
            oinchannel (int, optional): Number of channels in the raw input tensor `x`.
                Required whenever `inalignway` is set.
            linear2prb (bool): Enable linear-probe mode in `parameters2opt` (default: False).
            shortcut (bool): Enable shortcut connection handling (default: False).
            growth_factor (int): Channel growth factor passed to `ResidualConvProjection`
                (default: 2).
            decoder_keys (Sequence[str], optional): Parameter name substrings treated as
                decoder/head layers during partial fine-tuning.
            head_keys (Sequence[str], optional): Parameter name substrings treated as
                final prediction head layers during linear probing.
        """
        super(IAFT2Base, self).__init__()
        if model is None:
            raise ValueError("`model` must be provided to IAFT2Base.")

        self.backbone: nn.Module = model
        # Keep `self.model` as an alias to `self.backbone` for backward compatibility
        # with external callers expecting `wrapper.model`.
        self.model: nn.Module = model

        self.input_channels = input_channels
        self.oinchannel = oinchannel if oinchannel is not None else input_channels
        self.num_classes = num_classes
        self.inalignway = inalignway
        self.linear_probe = linear2prb
        self.shortcut = shortcut

        # Configurable name patterns so `parameters2opt` generalizes across backbones
        # (e.g., Swin-Unet, SegFormer, U-Net, VMamba) without hardcoding one architecture.
        self.decoder_keys: List[str] = (
            list(decoder_keys)
            if decoder_keys is not None
            else ["decoder", "decode_head", "layers_up", "final_up", "final_conv", "output"]
        )
        self.head_keys: List[str] = (
            list(head_keys)
            if head_keys is not None
            else ["final_conv", "decode_head", "classifier", "head", "output"]
        )

        self.inalign: Optional[nn.Module] = None
        if self.inalignway is not None:
            if oinchannel is None:
                logger.warning(
                    "`oinchannel` was not explicitly provided; defaulting to `input_channels=%d`.",
                    self.oinchannel,
                )
            if self.inalignway == "conv2d":
                # Preserve spatial resolution (H x W) for odd kernel sizes.
                padding = kernel_size // 2
                self.inalign = nn.Conv2d(
                    self.oinchannel,
                    self.input_channels,
                    kernel_size=kernel_size,
                    padding=padding,
                    bias=False,
                )
            elif self.inalignway == "linear":
                # Channel-wise linear projection applied per pixel across spectral bands.
                self.inalign = nn.Linear(self.oinchannel, self.input_channels)
            elif self.inalignway == "mconvres":
                self.inalign = ResidualConvProjection(
                    self.oinchannel,
                    self.input_channels,
                    kernel_size=kernel_size,
                    base_channels=basechannel,
                    num_layers=npreslayer,
                    growth_factor=growth_factor,
                )
            else:
                raise ValueError(
                    f"Unsupported `inalignway='{self.inalignway}'`. Expected None, "
                    "'conv2d', 'linear', or 'mconvres'."
                )

        # Normalization and activation applied after non-MRCB alignment layers before
        # feeding the backbone. Use `self.input_channels` (not an external config dict).
        self.in_batch_norm = nn.BatchNorm2d(self.input_channels)
        self.in_act = nn.PReLU()

    def _apply_optional_output_shortcut(self, logits: torch.Tensor, ref_tensor: torch.Tensor) -> torch.Tensor:
        """
        Add a channel-aggregated residual term only when spatial and channel shapes match.
        This avoids shape crashes if `logits` has `num_classes` channels while `ref_tensor`
        has `input_channels` or `oinchannel` channels.
        """
        if not self.shortcut:
            return logits
        reduced = torch.sum(ref_tensor, dim=1, keepdim=True)
        if reduced.shape == logits.shape:
            return logits + reduced
        if reduced.size(1) == 1 and logits.size(1) > 1:
            return logits + reduced.expand_as(logits)
        logger.debug(
            "Skipping output shortcut addition due to shape mismatch: logits=%s, shortcut=%s",
            tuple(logits.shape),
            tuple(reduced.shape),
        )
        return logits

    def forward_vanilla(self, x: torch.Tensor) -> torch.Tensor:
        """Pass input directly (repeating single-channel inputs to 3 channels if needed)."""
        if x.size(1) == 1 and self.input_channels == 3:
            x = x.repeat(1, 3, 1, 1)
        logits = self.backbone(x)
        return self._apply_optional_output_shortcut(logits, x)

    def forward_inalign_mlp(self, x: torch.Tensor) -> torch.Tensor:
        """Apply per-pixel linear channel alignment `(B, C_in, H, W) -> (B, C_target, H, W)`."""
        if not isinstance(self.inalign, nn.Linear):
            raise RuntimeError("`self.inalign` must be an `nn.Linear` for `'linear'` mode.")
        batch_size, _, height, width = x.shape
        # Move channels last so `nn.Linear` projects `oinchannel -> input_channels` per pixel.
        x_hwc = x.permute(0, 2, 3, 1).contiguous().view(batch_size, height * width, -1)
        projected = self.inalign(x_hwc)
        x_aligned = projected.view(batch_size, height, width, self.input_channels).permute(0, 3, 1, 2).contiguous()
        x_aligned = self.in_batch_norm(x_aligned)
        x_aligned = self.in_act(x_aligned)
        logits = self.backbone(x_aligned)
        return self._apply_optional_output_shortcut(logits, x_aligned)

    def forward_inalign_conv(self, x: torch.Tensor) -> torch.Tensor:
        """Apply 2D convolutional input alignment followed by BatchNorm and PReLU."""
        if not isinstance(self.inalign, nn.Module):
            raise RuntimeError("`self.inalign` is not initialized for `'conv2d'` mode.")
        x_aligned = self.inalign(x)
        x_aligned = self.in_batch_norm(x_aligned)
        x_aligned = self.in_act(x_aligned)
        logits = self.backbone(x_aligned)
        return self._apply_optional_output_shortcut(logits, x_aligned)

    def forward_inalign_mconvres(self, x: torch.Tensor) -> torch.Tensor:
        """
        Apply `ResidualConvProjection` (`mconvres`), pass aligned features to `self.backbone`,
        and combine with the returned shortcut tensor when `self.shortcut` is enabled.
        """
        if self.inalign is None:
            raise RuntimeError("`self.inalign` is not initialized for `'mconvres'` mode.")
        xprj, shortcut = self.inalign(x)
        logits = self.backbone(xprj)
        if self.shortcut and shortcut is not None:
            if shortcut.shape == logits.shape:
                logits = logits + shortcut
            elif shortcut.size(1) == 1 and logits.size(1) > 1:
                logits = logits + shortcut.expand_as(logits)
        return logits

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run forward pass using the configured `inalignway` strategy."""
        if self.inalignway is None:
            return self.forward_vanilla(x)
        if self.inalignway == "conv2d":
            return self.forward_inalign_conv(x)
        if self.inalignway == "linear":
            return self.forward_inalign_mlp(x)
        if self.inalignway == "mconvres":
            return self.forward_inalign_mconvres(x)
        raise ValueError(f"Unsupported `inalignway='{self.inalignway}'.")

    def _matches_any_key(self, param_name: str, keys: Iterable[str]) -> bool:
        """Return True if `param_name` matches any configured layer substring."""
        return any(key in param_name for key in keys)

    def parameters2opt(self, mode: str) -> List[nn.Parameter]:
        """
        Configure `requires_grad` flags and return trainable parameters for the requested stage.

        Supported modes:
            - `'all'`: Train both `self.inalign` (if present) and `self.backbone`.
            - `'inalign'`: Freeze `self.backbone`; train only `self.inalign` (Stage 1 alignment).
            - `'inalign_lprobe'`: Freeze backbone except head layers (`self.head_keys`); train
              `self.inalign` and head layers.
            - `'inalign_decoder'`: Freeze encoder/other layers; train `self.inalign` and
              decoder/head layers (`self.decoder_keys`).
            - `'lprobe'`: Freeze `self.inalign` and non-head backbone layers; train only head layers.
            - `'decoder'`: Freeze `self.inalign` and non-decoder backbone layers; train only
              decoder/head layers.
        """
        align_params = list(self.inalign.parameters()) if self.inalign is not None else []
        backbone_named_params = list(self.backbone.named_parameters())

        if mode == "all":
            for p in align_params:
                p.requires_grad = True
            for _, p in backbone_named_params:
                p.requires_grad = True
            reparameters = align_params + [p for _, p in backbone_named_params]

        elif mode == "inalign":
            for _, p in backbone_named_params:
                p.requires_grad = False
            for p in align_params:
                p.requires_grad = True
            reparameters = align_params

        elif mode == "inalign_lprobe":
            for p in align_params:
                p.requires_grad = True
            lprobe_params: List[nn.Parameter] = []
            for name, p in backbone_named_params:
                is_head = self._matches_any_key(name, self.head_keys)
                p.requires_grad = is_head
                if is_head:
                    lprobe_params.append(p)
            reparameters = align_params + lprobe_params

        elif mode == "inalign_decoder":
            for p in align_params:
                p.requires_grad = True
            decoder_params: List[nn.Parameter] = []
            for name, p in backbone_named_params:
                is_dec = self._matches_any_key(name, self.decoder_keys)
                p.requires_grad = is_dec
                if is_dec:
                    decoder_params.append(p)
            reparameters = align_params + decoder_params

        elif mode == "lprobe":
            for p in align_params:
                p.requires_grad = False
            lprobe_params = []
            for name, p in backbone_named_params:
                is_head = self._matches_any_key(name, self.head_keys)
                p.requires_grad = is_head
                if is_head:
                    lprobe_params.append(p)
            reparameters = lprobe_params

        elif mode == "decoder":
            for p in align_params:
                p.requires_grad = False
            decoder_params = []
            for name, p in backbone_named_params:
                is_dec = self._matches_any_key(name, self.decoder_keys)
                p.requires_grad = is_dec
                if is_dec:
                    decoder_params.append(p)
            reparameters = decoder_params

        else:
            logger.warning("Unknown optimization mode '%s'; returning empty parameter list.", mode)
            reparameters = []

        total_params = sum(p.numel() for p in reparameters)
        logger.info("Mode '%s' -> total trainable parameters: %d", mode, total_params)
        print(f"Total parameters to be optimized: {total_params}")
        return reparameters

    def load_from(
        self,
        pretrained_path: Optional[str],
        device: str = "cpu",
        drop_head: bool = False,
        strict: bool = False,
    ) -> None:
        """
        Load pretrained weights into `self.backbone` (or full wrapper if checkpoint keys match).

        Handles raw `state_dict` checkpoints, wrapped dicts (`'state_dict'`, `'model'`,
        `'net'`), and `DataParallel` `'module.'` prefixes without replacing `self.model`
        with a dictionary.

        Args:
            pretrained_path (str, optional): Path to checkpoint file.
            device (str): Map location passed to `torch.load` (default: `'cpu'`).
            drop_head (bool): Exclude parameters matching `self.head_keys` when loading
                (useful when `num_classes` changes across tasks).
            strict (bool): Forwarded to `load_state_dict` (default: `False`).
        """
        if pretrained_path is None:
            print("none pretrain")
            return

        print(f"pretrained_path: {pretrained_path}")
        checkpoint = torch.load(pretrained_path, map_location=device)

        if isinstance(checkpoint, dict):
            for wrapper_key in ("state_dict", "model", "net"):
                if wrapper_key in checkpoint and isinstance(checkpoint[wrapper_key], dict):
                    checkpoint = checkpoint[wrapper_key]
                    break

        if not isinstance(checkpoint, dict):
            logger.warning(
                "Loaded checkpoint at '%s' is type %s rather than a state_dict; skipping load_state_dict.",
                pretrained_path,
                type(checkpoint),
            )
            return

        # Strip DataParallel prefix if present and optionally drop task-specific head weights.
        cleaned_state = {}
        for k, v in checkpoint.items():
            clean_k = k[7:] if k.startswith("module.") else k
            if drop_head and self._matches_any_key(clean_k, self.head_keys):
                continue
            cleaned_state[clean_k] = v

        # Prefer loading into `self.backbone`; fall back or strip `backbone.` prefix if needed.
        backbone_keys = set(self.backbone.state_dict().keys())
        backbone_state = {}
        for k, v in cleaned_state.items():
            sub_k = k[len("backbone.") :] if k.startswith("backbone.") else k
            if sub_k in backbone_keys:
                backbone_state[sub_k] = v

        if backbone_state:
            missing, unexpected = self.backbone.load_state_dict(backbone_state, strict=strict)
            logger.info(
                "Loaded %d backbone tensors from '%s' (missing=%d, unexpected=%d).",
                len(backbone_state),
                pretrained_path,
                len(missing),
                len(unexpected),
            )
        else:
            missing, unexpected = self.load_state_dict(cleaned_state, strict=strict)
            logger.info(
                "Loaded wrapper state from '%s' (missing=%d, unexpected=%d).",
                pretrained_path,
                len(missing),
                len(unexpected),
            )


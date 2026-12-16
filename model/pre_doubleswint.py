# coding=utf-8
from __future__ import absolute_import, division, print_function

import json
import logging

import torch
import torch.nn as nn

from .Transformer_SSL.models.swin_transformer import DoubleSwinTransformerSegmentation
# NOTE: `build_model` was used but not imported in the original snippet.
# Adjust this import to wherever your project defines it.
from .Transformer_SSL.models.build import build_model   
from .utils import dotdictify
from .iaft2gbase import IAFT2Base          # same base module as preSwinUnet

logger = logging.getLogger(__name__)


class preDoubleTSwinT(IAFT2Base):
    """Double Swin Transformer wrapper with input alignment, built on IAFT2Base."""

    def __init__(self, doubleformer=None, inchannel=13, num_classes=1, inalignway=None,
                 npreslayer=1, basechannel=3, oinchannel=None, linear2prb=False,
                 kernel_size=3, shortcut=True, growth_factor=2):
        backbone_ready = doubleformer is not None
        if doubleformer is None:
            # The real backbone is built later in load_from(); the base class
            # requires a module, so use a placeholder until then.
            doubleformer = nn.Identity()

        super().__init__(
            input_channels=inchannel,
            model=doubleformer,
            num_classes=num_classes,
            inalignway=inalignway,
            kernel_size=kernel_size,
            npreslayer=npreslayer,
            basechannel=basechannel,
            oinchannel=oinchannel,
            linear2prb=linear2prb,
            shortcut=shortcut,                  # True = original behavior
            growth_factor=growth_factor,
            decoder_keys=["decoder"],           # original: 'decoder' in name
            head_keys=["output"],               # original: "output" in name
        )
        self._backbone_ready = backbone_ready

    # Backward-compatible alias (property: not registered as a second submodule)
    @property
    def doubleformer(self):
        return self.backbone

    def forward(self, x):
        if not self._backbone_ready:
            raise RuntimeError("Backbone not built. Pass `doubleformer=` or call load_from() first.")
        return super().forward(x)

    def load_from(self, pretrained_base_path, device="cpu"):
        """
        Build the Double Swin Transformer from `pretrained_base_path`, which must contain:
            - backbone_config.json : model configuration
            - swin_t.pth           : checkpoint with 'backbone1.*' / 'backbone2.*' weights
        """
        if pretrained_base_path is None:
            if not self._backbone_ready:
                raise ValueError("pretrained_base_path is required when no `doubleformer` was passed.")
            print("none pretrain")
            return

        print("pretrained_path:{}".format(pretrained_base_path))
        with open(pretrained_base_path + "/backbone_config.json", "r") as fp:
            swin_conf = dotdictify(json.load(fp))

        s1_backbone = build_model(swin_conf.model_config)
        swin_conf.model_config.MODEL.SWIN.IN_CHANS = 13
        s2_backbone = build_model(swin_conf.model_config)

        checkpoint = torch.load(pretrained_base_path + "/swin_t.pth", map_location=device)
        weights = checkpoint["state_dict"]
        s1_weights = {k[len("backbone1."):]: v for k, v in weights.items() if "backbone1" in k}
        s2_weights = {k[len("backbone2."):]: v for k, v in weights.items() if "backbone2" in k}
        s1_backbone.load_state_dict(s1_weights)
        s2_backbone.load_state_dict(s2_weights)

        backbone = DoubleSwinTransformerSegmentation(
            s2_backbone, s1_backbone, out_dim=self.num_classes,
            device=device, freeze_layers=True,
        ).to(device)

        self.backbone = backbone
        if "model" in self._modules:            # keep the base-class alias in sync
            self.model = backbone
        self._backbone_ready = True




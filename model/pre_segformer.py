# coding=utf-8
from __future__ import absolute_import, division, print_function

import logging

import torch.nn as nn

from .segformerbseg import SegformerBinarySeg
from .iaft2gbase import IAFT2Base          # same base module as preSwinUnet

logger = logging.getLogger(__name__)


class preSegFormer(IAFT2Base):
    """SegFormer wrapper with input alignment, built on IAFT2Base."""

    def __init__(self, segformer=None, inchannel=3, num_classes=1, inalignway=None,
                 npreslayer=1, basechannel=3, oinchannel=None, linear2prb=False,
                 kernel_size=3, shortcut=True, growth_factor=2, img_size=224):
        backbone_ready = segformer is not None
        if segformer is None:
            # The real backbone is built later in load_from(); the base class
            # requires a module, so use a placeholder until then.
            segformer = nn.Identity()

        super().__init__(
            input_channels=inchannel,
            model=segformer,
            num_classes=num_classes,
            inalignway=inalignway,
            kernel_size=kernel_size,
            npreslayer=npreslayer,
            basechannel=basechannel,
            oinchannel=oinchannel,
            linear2prb=linear2prb,
            shortcut=shortcut,                  # True = original behavior
            growth_factor=growth_factor,
            decoder_keys=["decode"],            # original: 'decode' in name
            head_keys=["classifier"],           # original: "classifier" in name
        )
        self.img_size = img_size
        self._backbone_ready = backbone_ready

    # Backward-compatible alias (property: not registered as a second submodule)
    @property
    def segformer(self):
        return self.backbone

    def forward(self, x):
        if not self._backbone_ready:
            raise RuntimeError("Backbone not built. Pass `segformer=` or call load_from() first.")
        return super().forward(x)

    def load_from(self, pretrained_path, device="cpu"):
        """Build the SegFormer binary-segmentation backbone from `pretrained_path`."""
        if pretrained_path is None:
            if not self._backbone_ready:
                raise ValueError("pretrained_path is required when no `segformer` was passed.")
            print("none pretrain")
            return

        print("pretrained_path:{}".format(pretrained_path))
        backbone = SegformerBinarySeg(
            pretrained_model_name=pretrained_path,
            num_classes=self.num_classes,
            height=self.img_size,
            width=self.img_size,
        )
        backbone.to(device)

        self.backbone = backbone
        if "model" in self._modules:            # keep the base-class alias in sync
            self.model = backbone
        self._backbone_ready = True



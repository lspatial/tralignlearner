# coding=utf-8
from __future__ import absolute_import, division, print_function

import copy
import logging

import torch

from .swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys
from .iaft2gbase import IAFT2Base          # adjust to your base-class module name

logger = logging.getLogger(__name__)


class preSwinUnet(IAFT2Base):
    """Swin-Unet wrapper with input alignment, built on IAFT2Base."""

    # Exact parameter names treated as decoder params (original `full_key`).
    FULL_KEYS = ("norm.weight", "norm.bias")

    def __init__(self, config, num_classes=1, inalignway=None, npreslayer=1,
                 basechannel=3, oinchannel=None, linear2prb=False,
                 kernel_size=3, shortcut=True, growth_factor=2):
        swin_unet = SwinTransformerSys(
            img_size=config.DATA.IMG_SIZE,
            patch_size=config.MODEL.SWIN.PATCH_SIZE,
            in_chans=config.MODEL.SWIN.IN_CHANS,
            num_classes=num_classes,
            embed_dim=config.MODEL.SWIN.EMBED_DIM,
            depths=config.MODEL.SWIN.DEPTHS,
            num_heads=config.MODEL.SWIN.NUM_HEADS,
            window_size=config.MODEL.SWIN.WINDOW_SIZE,
            mlp_ratio=config.MODEL.SWIN.MLP_RATIO,
            qkv_bias=config.MODEL.SWIN.QKV_BIAS,
            qk_scale=config.MODEL.SWIN.QK_SCALE,
            drop_rate=config.MODEL.DROP_RATE,
            drop_path_rate=config.MODEL.DROP_PATH_RATE,
            ape=config.MODEL.SWIN.APE,
            patch_norm=config.MODEL.SWIN.PATCH_NORM,
            use_checkpoint=config.TRAIN.USE_CHECKPOINT,
        )
        super().__init__(
            input_channels=config.MODEL.SWIN.IN_CHANS,
            model=swin_unet,
            num_classes=num_classes,
            inalignway=inalignway,
            kernel_size=kernel_size,
            npreslayer=npreslayer,
            basechannel=basechannel,
            oinchannel=oinchannel,
            linear2prb=linear2prb,
            shortcut=shortcut,                       # True = original behavior
            growth_factor=growth_factor,
            decoder_keys=["layers_up", "concat_back_dim", "norm_up",
                          "up.norm", "up.expand", "output"],
            head_keys=["output"],
        )
        self.config = config

    # Backward-compatible alias (property: not registered as a second submodule)
    @property
    def swin_unet(self):
        return self.backbone

    def _matches_any_key(self, param_name, keys):
        # Original logic: decoder = substring keys OR exact names in FULL_KEYS.
        if keys is self.decoder_keys and param_name in self.FULL_KEYS:
            return True
        return super()._matches_any_key(param_name, keys)

    def load_from(self, pretrained_path, device="cpu"):
        """Load Swin pretrained weights, mirroring encoder layers into layers_up."""
        if pretrained_path is None:
            print("none pretrain")
            return

        print("pretrained_path:{}".format(pretrained_path))
        pretrained_dict = torch.load(pretrained_path, map_location=device)

        if "model" not in pretrained_dict:
            print("---start load pretrained model by splitting---")
            pretrained_dict = {k[17:]: v for k, v in pretrained_dict.items()}
            for k in list(pretrained_dict.keys()):
                if "output" in k:
                    print("delete key:{}".format(k))
                    del pretrained_dict[k]
            self.backbone.load_state_dict(pretrained_dict, strict=False)
            return

        pretrained_dict = pretrained_dict["model"]
        print("---start load pretrained model of swin encoder---")

        model_dict = self.backbone.state_dict()
        full_dict = copy.deepcopy(pretrained_dict)
        for k, v in pretrained_dict.items():
            if "layers." in k:
                current_layer_num = 3 - int(k[7:8])
                full_dict[f"layers_up.{current_layer_num}{k[8:]}"] = v
        for k in list(full_dict.keys()):
            if k in model_dict and full_dict[k].shape != model_dict[k].shape:
                print("delete:{};shape pretrain:{};shape model:{}".format(
                    k, full_dict[k].shape, model_dict[k].shape))
                del full_dict[k]
        self.backbone.load_state_dict(full_dict, strict=False)




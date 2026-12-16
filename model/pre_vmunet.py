# coding=utf-8
from __future__ import absolute_import, division, print_function

import logging
import re

import torch

from .vmunet.vmunet import VMUNet
from .iaft2gbase import IAFT2Base          # same base module as preSwinUnet

logger = logging.getLogger(__name__)


class preVMUNet(IAFT2Base):
    """VMUNet wrapper with input alignment, built on IAFT2Base."""

    # Exact parameter names treated as decoder params (original `full_key`).
    FULL_KEYS = ("norm.weight", "norm.bias")

    def __init__(self, config=None, num_classes=1, inalignway=None, npreslayer=1,
                 basechannel=3, oinchannel=None, linear2prb=False,
                 kernel_size=3, shortcut=False, growth_factor=2):
        if config is None:
            config = {
                'num_classes': num_classes,
                'input_channels': 3,
                # ----- VM-UNet ----- #
                'depths': [2, 2, 2, 2],
                'depths_decoder': [2, 2, 2, 1],
                'drop_path_rate': 0.2,
                'load_ckpt_path': '/sde/wkspace/vm_unet_pretrained/pre_trained_weights/vmamba_small_e238_ema.pth',
            }
        vmunet = VMUNet(
            num_classes=config['num_classes'],
            input_channels=config['input_channels'],
            depths=config['depths'],
            depths_decoder=config['depths_decoder'],
            drop_path_rate=config['drop_path_rate'],
            load_ckpt_path=config['load_ckpt_path'],
        )
        vmunet.load_from()          # original behavior: load the default ckpt at build time

        super().__init__(
            input_channels=config['input_channels'],
            model=vmunet,
            num_classes=num_classes,
            inalignway=inalignway,
            kernel_size=kernel_size,
            npreslayer=npreslayer,
            basechannel=basechannel,
            oinchannel=oinchannel,
            linear2prb=linear2prb,
            shortcut=shortcut,                  # original default: False
            growth_factor=growth_factor,
            decoder_keys=["layers_up", "final_up", "final_conv"],
            head_keys=["final_conv"],
        )
        self.config = config

    # Backward-compatible alias (property: not registered as a second submodule)
    @property
    def vmunet(self):
        return self.backbone

    def _matches_any_key(self, param_name, keys):
        # Original logic: decoder = substring keys OR exact names in FULL_KEYS.
        if keys is self.decoder_keys and param_name in self.FULL_KEYS:
            return True
        return super()._matches_any_key(param_name, keys)

    def load_from(self, pretrained_path, device='cpu', drop_head=True):
        """
        Load into the inner VSSM (self.backbone.vmunet). Accepts either:
          - ImageNet VMamba ckpt (encoder weights, mirrored into the decoder), or
          - a trained VMUNet / preVMUNet ckpt (optionally DataParallel-wrapped).
        drop_head: skip the segmentation head 'final_conv' (new task / class count).
        """
        if pretrained_path is None:
            print("none pretrain")
            return
        print(f"pretrained_path: {pretrained_path}")
        ckpt = torch.load(pretrained_path, map_location='cpu')
        for key in ('model', 'state_dict', 'model_state_dict'):   # unwrap if nested
            if isinstance(ckpt, dict) and key in ckpt:
                ckpt = ckpt[key]
                break

        def strip(k):   # 'module.backbone.vmunet.layers...' -> 'layers...'
            if k.startswith('module.'):
                k = k[len('module.'):]
            for prefix in ('backbone.', 'vmunet.'):
                while k.startswith(prefix):
                    k = k[len(prefix):]
            return k

        sd = {strip(k): v for k, v in ckpt.items()}
        # trained ckpts contain decoder / head keys; ImageNet VMamba ones do not
        is_imagenet = not any(k.startswith(('layers_up.', 'final_conv')) for k in sd)

        if is_imagenet:   # mirror encoder stage i into decoder stage 3-i
            for k, v in list(sd.items()):
                m = re.match(r'layers\.(\d+)\.(.*)', k)
                if m:
                    sd[f'layers_up.{3 - int(m.group(1))}.{m.group(2)}'] = v
        if drop_head:
            sd = {k: v for k, v in sd.items() if not k.startswith('final_conv')}

        target = self.backbone.vmunet          # inner VSSM
        msd = target.state_dict()
        ok, bad_shape, unmatched = {}, [], []
        for k, v in sd.items():
            if k not in msd:
                unmatched.append(k)
            elif msd[k].shape != v.shape:
                bad_shape.append((k, tuple(v.shape), tuple(msd[k].shape)))
            else:
                ok[k] = v
        if len(ok) == 0:
            raise RuntimeError(f'No tensors matched. ckpt keys: {list(sd)[:3]}, model keys: {list(msd)[:3]}')
        target.load_state_dict(ok, strict=False)

        # input-alignment layers live in the wrapper itself (only in trained ckpts)
        n_extra = 0
        if not is_imagenet:
            own = self.state_dict()
            extra = {}
            for k, v in ckpt.items():
                k2 = k[len('module.'):] if k.startswith('module.') else k
                if k2.startswith(('inalign.', 'in_batch_norm.', 'in_act.')) \
                        and k2 in own and own[k2].shape == v.shape:
                    extra[k2] = v
            if extra:
                self.load_state_dict(extra, strict=False)
            n_extra = len(extra)

        print(f"{'ImageNet VMamba' if is_imagenet else 'trained'} ckpt | loaded {len(ok)}/{len(msd)} "
              f"VSSM tensors (+{n_extra} inalign) | shape-mismatch {len(bad_shape)} | "
              f"not in model {len(unmatched)}")
        for k, a, b in bad_shape[:5]:
            print(f"  shape mismatch: {k} ckpt{a} vs model{b}")
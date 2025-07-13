# coding=utf-8
from __future__ import absolute_import
from __future__ import division
from __future__ import print_function

import copy
import logging
import math

from os.path import join as pjoin

import torch
import torch.nn as nn
import numpy as np
import torch.nn.init as init

from torch.nn import CrossEntropyLoss, Dropout, Softmax, Linear, Conv2d, LayerNorm
from torch.nn.modules.utils import _pair
from scipy import ndimage
from .swin_transformer_unet_skip_expand_decoder_sys import SwinTransformerSys
from .projection_mconvres import ResidualConvProjection 
logger = logging.getLogger(__name__)

class preSwinUnet(nn.Module):
    """
    A flexible preprocessing module for Swin U-Net  architectures with multiple
    input alignment strategies.

    This module provides a configurable input preprocessing layer that can:
    - Bypass input (vanilla mode, no input alignment)
    - Apply 2D convolution-based alignment
    - Use linear projection for input transformation
    - Employ multi-layer residual convolution projection

    Key Features:
    - Supports dynamic input channel adaptation
    - Provides multiple input alignment strategies
    - Enables flexible parameter optimization modes
    - Compatible with pre-trained backbone models

    Attributes:
        swin_unet (nn.Module): The underlying Swin Unet model
        inalign (nn.Module): Input alignment module based on selected strategy
        num_classes (int): Number of output classification categories
        linear_probe (bool): Flag for linear probing mode

    """
    def __init__(self, config, num_classes=1, inalignway=None,npreslayer=1,basechannel=3,
                 oinchannel=None,linear2prb=False):
        """

        Initialize the preSwinUnet model.

        Args:
            config (object): Configuration object containing model hyperparameters
            num_classes (int): Number of output classes (default: 1)
            inalignway (str, optional): Input alignment method
                - None: Vanilla pass-through
                - 'conv2d': Convolutional alignment
                - 'linear': Linear projection
                - 'mconvres': Multi-layer residual convolution projection
            npreslayer (int, optional): Number of residual layers for 'mconvres' strategy.
                Defaults to 1.
            basechannel (int, optional): Base channel count for residual projection for
            'mconvres' strategy.
                Defaults to 3.
            oinchannel (int, optional): Original input channel number
            linear2prb (bool, optional): Enable linear probing mode. Defaults to False.
        """
        super(preSwinUnet, self).__init__()
        self.num_classes = num_classes
        self.config = config
        self.swin_unet = SwinTransformerSys(img_size=config.DATA.IMG_SIZE,
                                            patch_size=config.MODEL.SWIN.PATCH_SIZE,
                                            in_chans=config.MODEL.SWIN.IN_CHANS,
                                            num_classes=self.num_classes,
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
                                            use_checkpoint=config.TRAIN.USE_CHECKPOINT)
        self.inalignway = inalignway
        self.inalign = None
        if self.inalignway is not None:
            if inalignway == 'conv2d':
                #self.inalign = torch.nn.Conv2d(oinchannel, config.MODEL.SWIN.IN_CHANS,
                #                               kernel_size=1, stride=1, padding=0, bias=True)
                self.inalign = torch.nn.Conv2d(oinchannel, config.MODEL.SWIN.IN_CHANS,
                                           kernel_size=3, padding=1, bias=False)
            elif inalignway == 'linear':
                self.inalign = torch.nn.Linear(oinchannel, config.MODEL.SWIN.IN_CHANS)
            elif inalignway == 'mconvres':
                self.inalign = ResidualConvProjection(oinchannel, config.MODEL.SWIN.IN_CHANS,\
                                base_channels=basechannel,num_layers=npreslayer,
                                growth_factor=2)
        self.linear_probe = linear2prb
        self.in_batch_norm = nn.BatchNorm2d(config.MODEL.SWIN.IN_CHANS)
        self.in_act= nn.PReLU()

    def forward_vanilla(self, x,shortcut=True):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        logits = self.swin_unet(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits

    def forward_inalign_mlp(self, x,shortcut=True):
        batch_size, channels, height, width = x.shape
        flattened_input = x.view(batch_size, height * width, channels)
        x = self.inalign(flattened_input)  # Shape: (Batch, Height*Width, 5)
        x = x.view(batch_size,channels, height, width)
        x = self.in_batch_norm(x)
        x = self.in_act(x)
        logits = self.swin_unet(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits

    def forward_inalign_conv(self, x,shortcut=True):
        x = self.inalign(x)
        x = self.in_batch_norm(x)
        x = self.in_act(x)
        logits = self.swin_unet(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits
      
    def forward_inalign_mconvres(self, x):
        xprj,shortcut = self.inalign(x)
        x = self.swin_unet(xprj)
        logits = x + shortcut
        return logits  

    def forward(self,x):
        if self.inalignway  is None:
            logits=self.forward_vanilla(x)
        elif self.inalignway == 'conv2d':
            logits = self.forward_inalign_conv(x)
        elif self.inalignway == 'linear':
            logits = self.forward_inalign_mlp(x)
        elif self.inalignway == 'mconvres':
            logits = self.forward_inalign_mconvres(x)            
        else:
            return None
        return logits

    def parameters2opt(self,mode):
        """
       Dynamically configure trainable parameters based on optimization strategy.
       Args:
           mode (str): Parameter optimization mode. Supports:
               - 'all': Optimize all parameters
               - 'inalign': Optimize only input alignment parameters
               - 'inalign_lprobe': Optimize input alignment and linear probe
               - 'inalign_decoder': Optimize input alignment and decoder
               - 'lprobe': Optimize only linear probe
               - 'decoder': Optimize only decoder parameters
       Returns:
           list: Trainable model parameters
        """
        decoder_key=['layers_up','concat_back_dim','norm_up','up.norm','up.expand','output']
        full_key=['norm.weight','norm.bias']
        if mode=='all':
            reparameters = list(self.swin_unet.parameters())
            if self.inalign is not None:
                reparameters=reparameters +list(self.inalign.parameters()) 
            for param in reparameters: param.requires_grad = True
        elif mode=='inalign':
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters())
                for name, param in self.swin_unet.named_parameters():
                    param.requires_grad = False
        elif mode=='inalign_lprobe':
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters())
            if self.linear_probe:
                lprobe_params = [param for name, param in self.swin_unet.named_parameters() if "output" in name]
                for name, param in self.swin_unet.named_parameters():
                    if "output" not in name:
                        param.requires_grad = False
                reparameters=reparameters+lprobe_params
        elif mode=='inalign_decoder':
            decoder_params = [param for name, param in self.swin_unet.named_parameters() 
                         if name in full_key or len([True for akey in decoder_key if akey in name])>0]
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters()) + decoder_params 
            else: 
                reparameters= decoder_params  
            for name, param in self.swin_unet.named_parameters():
                ios = [True for akey in decoder_key if akey in name]
                if name not in full_key and len(ios)==0: 
                    param.requires_grad = False
        elif mode=='lprobe':
            reparameters = [param for name, param in self.swin_unet.named_parameters() if "output" in name]
            for name, param in self.swin_unet.named_parameters():
                if "output" not in name:
                    param.requires_grad = False
            if self.inalign is not None:
                for name, param in self.inalign.named_parameters():
                    param.requires_grad = False
        elif mode=='decoder':
            decoder_params = [param for name, param in self.swin_unet.named_parameters() 
                         if name in full_key or len([True for akey in decoder_key if akey in name])>0]
            reparameters= decoder_params          
            for name, param in self.swin_unet.named_parameters():
               ios = [True for akey in decoder_key if akey in name]
               if name not in full_key and len(ios)==0: 
                    param.requires_grad = False
        else:
            reparameters = []
        total_params = sum(p.numel() for p in reparameters)
        print(f"Total parameters to be optimized: {total_params}")            
        return reparameters


    def load_from(self, pretrained_path, device):
        """
         Load pretrained weights for Swin UNet with advanced handling.

            This method supports:
            - Loading from checkpoint files
            - Mapping layer names between different model architectures
            - Handling potential shape mismatches in model layers
            - Selective weight loading with non-strict state dict update

            Args:
                pretrained_path (str): Path to the pretrained model checkpoint
                device (torch.device): Device to load the model weights onto (CPU/CUDA)

            Key Steps:
            1. Load pretrained weights from file
            2. Handle different checkpoint formats
            3. Perform layer name remapping
            4. Filter out incompatible layers
            5. Update model state dictionary
        """
        if pretrained_path is not None:
            print("pretrained_path:{}".format(pretrained_path))
            # device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
            pretrained_dict = torch.load(pretrained_path, map_location=device)
            if "model" not in pretrained_dict:
                print("---start load pretrained modle by splitting---")
                pretrained_dict = {k[17:]: v for k, v in pretrained_dict.items()}
                for k in list(pretrained_dict.keys()):
                    if "output" in k:
                        print("delete key:{}".format(k))
                        del pretrained_dict[k]
                msg = self.swin_unet.load_state_dict(pretrained_dict, strict=False)
                # print(msg)
                return
            pretrained_dict = pretrained_dict['model']
            print("---start load pretrained modle of swin encoder---")

            model_dict = self.swin_unet.state_dict()
            full_dict = copy.deepcopy(pretrained_dict)
            for k, v in pretrained_dict.items():
                if "layers." in k:
                    current_layer_num = 3 - int(k[7:8])
                    current_k = "layers_up." + str(current_layer_num) + k[8:]
                    full_dict.update({current_k: v})
            for k in list(full_dict.keys()):
                if k in model_dict:
                    if full_dict[k].shape != model_dict[k].shape:
                        print("delete:{};shape pretrain:{};shape model:{}".format(k, v.shape, model_dict[k].shape))
                        del full_dict[k]
            msg = self.swin_unet.load_state_dict(full_dict, strict=False)
            # print(msg)
        else:
            print("none pretrain")




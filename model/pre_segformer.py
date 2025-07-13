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
from .segformerbseg import SegformerBinarySeg
from .projection_mconvres import ResidualConvProjection 
logger = logging.getLogger(__name__)

class preSegFormer(nn.Module):
    """
     A flexible preprocessing module for Segformer architectures with multiple
    input alignment strategies.

    This module provides a configurable input preprocessing layer that can:
    - Bypass input (vanilla mode, no input alignment))
    - Apply 2D convolution-based alignment
    - Use linear projection for input transformation
    - Employ multi-layer residual convolution projection

    Key Features:
    - Supports dynamic input channel adaptation
    - Provides multiple input alignment strategies
    - Enables flexible parameter optimization modes
    - Compatible with Segformer backbone models

    Attributes:
        segformer (nn.Module): The underlying Segformer model
        inalign (nn.Module): Input alignment layer based on selected strategy
        num_classes (int): Number of output classification categories
        linear_probe (bool): Flag for linear probing mode
    """

    def __init__(self, segformer=None,inchannel=3, num_classes=1, inalignway=None,npreslayer=1,
                 basechannel=3,
                 oinchannel=None,linear2prb=False):
        """
         Initialize the Segformer preprocessing module.

        Args:
            segformer (nn.Module, optional): Segformer backbone model
            inchannel (int, optional): Number of input channels after transformation.
                Defaults to 3.
            num_classes (int, optional): Total number of classification categories.
                Defaults to 1.
            inalignway (str, optional): Input alignment strategy. Options:
                - None: Vanilla pass-through
                - 'conv2d': Convolutional alignment
                - 'linear': Linear projection
                - 'mconvres': Multi-layer residual convolution projection
            npreslayer (int, optional): Number of residual layers for 'mconvres' strategy.
                Defaults to 1.
            basechannel (int, optional): Base channel count for residual projection for
            'mconvres' strategy
                Defaults to 3.
            oinchannel (int, optional): Original input channel count
            linear2prb (bool, optional): Enable linear probing mode. Defaults to False.
        """
        super(preSegFormer, self).__init__()
        self.num_classes = num_classes
        self.segformer = segformer
        self.inalignway = inalignway
        self.inalign = None
        if self.inalignway is not None:
            if inalignway == 'conv2d':
                self.inalign = torch.nn.Conv2d(oinchannel, inchannel,
                                           kernel_size=3, padding=1, bias=False)
            elif inalignway == 'linear':
                self.inalign = torch.nn.Linear(oinchannel, inchannel)
            elif inalignway == 'mconvres':
                self.inalign = ResidualConvProjection(oinchannel, inchannel,\
                                base_channels=basechannel,num_layers=npreslayer,
                                growth_factor=2)
        self.linear_probe = linear2prb
        self.in_batch_norm = nn.BatchNorm2d(inchannel)
        self.in_act= nn.PReLU()

    def forward_vanilla(self, x,shortcut=True):
        if x.size()[1] == 1:
            x = x.repeat(1, 3, 1, 1)
        logits = self.segformer(x)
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
        logits = self.segformer(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits

    def forward_inalign_conv(self, x,shortcut=True):
        x = self.inalign(x)
        x = self.in_batch_norm(x)
        x = self.in_act(x)
        logits = self.segformer(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits
      
    def forward_inalign_mconvres(self, x):
        xprj,shortcut = self.inalign(x)
        x = self.segformer(xprj)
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
            list: Trainable model parameters with specific optimization constraints
        Notes:
            - Selectively enables/disables gradient computation for model parameters
            - Provides fine-grained control over model fine-tuning
        """
        if mode=='all':
            reparameters = list(self.segformer.parameters())
            if self.inalign is not None:
                reparameters=reparameters +list(self.inalign.parameters()) 
            for param in reparameters: param.requires_grad = True
        elif mode=='inalign':
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters())
                for name, param in self.segformer.named_parameters():
                    param.requires_grad = False
        elif mode=='inalign_lprobe':
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters())
            if self.linear_probe:
                lprobe_params = [param for name, param in self.segformer.named_parameters() if "classifier" in name]
                for name, param in self.segformer.named_parameters():
                    if "classifier" not in name:
                        param.requires_grad = False
                reparameters=reparameters+lprobe_params
        elif mode=='inalign_decoder':
            decoder_params = [param for name, param in self.segformer.named_parameters() if 'decode' in name ]
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters()) + decoder_params 
            else: 
                reparameters= decoder_params  
            for name, param in self.segformer.named_parameters():
                if 'decode' not in name:
                    param.requires_grad = False
        elif mode=='lprobe':
            reparameters = [param for name, param in self.segformer.named_parameters() if "classifier" in name]
            for name, param in self.segformer.named_parameters():
                if "classifier" not in name:
                    param.requires_grad = False
            if self.inalign is not None:
                for name, param in self.inalign.named_parameters():
                    param.requires_grad = False
        elif mode=='decoder':
            decoder_params = [param for name, param in self.segformer.named_parameters()  if 'decode' in name ]
            reparameters= decoder_params          
            for name, param in self.segformer.named_parameters():
               if 'decode' not in name:
                    param.requires_grad = False
        else:
            reparameters = []
        total_params = sum(p.numel() for p in reparameters)
        print(f"Total parameters to be optimized: {total_params}")            
        return reparameters

    def load_from(self,pretrained_path,device):
        """
         Load a pre-trained Segformer model for binary segmentation.

        Args:
            pretrained_path (str): Path to the pre-trained model configuration or weights
            device (torch.device): Target device for model loading (CPU/GPU)

        Initializes:
            - Segformer model with binary segmentation configuration
            - Moves the model to the specified device

        Notes:
            - Uses SegformerBinarySeg for model initialization
            - Configures the model with a single output class
            - Sets a fixed input image size of 224x224
        """
        self.segformer=SegformerBinarySeg(pretrained_model_name=pretrained_path,
                           num_classes=1,
                           height=224,
                           width=224)
        self.segformer.to(device)






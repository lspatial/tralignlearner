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

from .Transformer_SSL.models import  build_model
from .Transformer_SSL.models.swin_transformer import DoubleSwinTransformerSegmentation
from .utils import dotdictify
import json
from .projection_mconvres import ResidualConvProjection
logger = logging.getLogger(__name__)

class preDoubleTSwinT(nn.Module):
    """
     A flexible input alignment module for Double Swin Transformer architectures
        with multiple input transformation strategies.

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
            doubleformer (nn.Module): The underlying Double Swin Transformer model
            inalign (nn.Module): Input alignment module based on selected strategy
            num_classes (int): Number of output classification categories
            linear_probe (bool): Flag for linear probing mode
    """
    def __init__(self, doubleformer=None,inchannel=13, num_classes=1, inalignway=None,
                 npreslayer=1,basechannel=3,
                 oinchannel=None,linear2prb=False):
        """
        Initialize the Double Swin Transformer module with the input alignment.

        Args:
            doubleformer (nn.Module, optional): Double Swin Transformer backbone model
            inchannel (int, optional): Number of input channels (of the pretrained model) after the
            input alignment transformation. Defaults to 13.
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
            'mconvres' strategy.
                Defaults to 3.
            oinchannel (int, optional): Original input channel number
            linear2prb (bool, optional): Enable linear probing mode. Defaults to False.
        """
        super(preDoubleTSwinT, self).__init__()
        self.num_classes = num_classes
        self.doubleformer = doubleformer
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
        logits = self.doubleformer(x)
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
        logits = self.doubleformer(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits

    def forward_inalign_conv(self, x,shortcut=True):
        x = self.inalign(x)
        x = self.in_batch_norm(x)
        x = self.in_act(x)
        logits = self.doubleformer(x)
        if shortcut:
            logits+=torch.sum(x,axis=1,keepdim=True)
        return logits
      
    def forward_inalign_mconvres(self, x):
        xprj,shortcut = self.inalign(x)
        x = self.doubleformer(xprj)
        logits = x + shortcut
        return logits  

    def forward(self,x):
        """
         Apply selected input alignment strategy and process through Double Swin Transformer.
        Args:
            x (torch.Tensor): Input feature tensor
        Returns:
            torch.Tensor: Transformed logits after input alignment and model processing
        """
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
        if mode=='all':
            reparameters = list(self.doubleformer.parameters())
            if self.inalign is not None:
                reparameters=reparameters +list(self.inalign.parameters()) 
            for param in reparameters: param.requires_grad = True
        elif mode=='inalign':
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters())
                for name, param in self.doubleformer.named_parameters():
                    param.requires_grad = False
        elif mode=='inalign_lprobe':
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters())
            if self.linear_probe:
                lprobe_params = [param for name, param in self.doubleformer.named_parameters() if "output" in name]
                for name, param in self.doubleformer.named_parameters():
                    if "output" not in name:
                        param.requires_grad = False
                reparameters=reparameters+lprobe_params
        elif mode=='inalign_decoder':
            decoder_params = [param for name, param in self.doubleformer.named_parameters() if 'decoder' in name]
            if self.inalign is not None:
                reparameters=list(self.inalign.parameters()) + decoder_params 
            else: 
                reparameters= decoder_params  
            for name, param in self.doubleformer.named_parameters():
                if 'decoder' not in name:
                    param.requires_grad = False
        elif mode=='lprobe':
            reparameters = [param for name, param in self.doubleformer.named_parameters() if "output" in name]
            for name, param in self.doubleformer.named_parameters():
                if "output" not in name:
                    param.requires_grad = False
            if self.inalign is not None:
                for name, param in self.inalign.named_parameters():
                    param.requires_grad = False
        elif mode=='decoder':
            decoder_params = [param for name, param in self.doubleformer.named_parameters() if "decoder" in name]
            reparameters= decoder_params          
            for name, param in self.doubleformer.named_parameters():
               if 'decoder' not in name:
                    param.requires_grad = False
        else:
            reparameters = []
        total_params = sum(p.numel() for p in reparameters)
        print(f"Total parameters to be optimized: {total_params}")            
        return reparameters

    def load_from(self,pretrained_base_path,device):
        """
        Load pre-trained weights for a Double Swin Transformer from a specified directory.
        This method performs a complex loading process for a two-backbone Swin Transformer:
        1. Reads the model configuration from a JSON file
        2. Builds two separate backbone models
        3. Loads pre-trained weights separately for each backbone
        4. Constructs a Double Swin Transformer Segmentation model

    Args:
        pretrained_base_path (str): Directory path containing:
            - backbone_config.json: Model configuration file
            - swin_t.pth: Pre-trained weights checkpoint
        device (torch.device): Target device for model loading (CPU/GPU)

    Key Steps:
        - Loads configuration using dotdictify for flexible access
        - Builds two backbone models with slightly different configurations
        - Extracts and loads weights for each backbone separately
        - Creates a DoubleSwinTransformerSegmentation with frozen layers

    Note:
        - Assumes a specific checkpoint structure with 'backbone1' and 'backbone2' weights
        - Modifies input channel count to 13 for the second backbone
        - Moves the final model to the specified device

    Raises:
            FileNotFoundError: If configuration or checkpoint files are missing
            ValueError: If checkpoint format is incorrect
        """
        configfl =pretrained_base_path+ "/backbone_config.json"
        with open(configfl, "r") as fp:
            swin_conf = dotdictify(json.load(fp))
        s1_backbone = build_model(swin_conf.model_config)
        swin_conf.model_config.MODEL.SWIN.IN_CHANS = 13
        s2_backbone = build_model(swin_conf.model_config)
        checkpoint = torch.load(pretrained_base_path+"/swin_t.pth")
        weights = checkpoint["state_dict"]
        s1_weights = {k[len("backbone1."):]: v for k, v in weights.items() if "backbone1" in k}
        s2_weights = {k[len("backbone2."):]: v for k, v in weights.items() if "backbone2" in k}
        s1_backbone.load_state_dict(s1_weights)
        s2_backbone.load_state_dict(s2_weights)
        self.doubleformer = DoubleSwinTransformerSegmentation(s2_backbone, s1_backbone, out_dim=1, device=device,
                                                  freeze_layers=True).to(device)







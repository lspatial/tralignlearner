import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import SegformerForSemanticSegmentation, SegformerConfig

class SegformerBinarySeg(nn.Module):
    def __init__(self,
                 pretrained_model_name='nvidia/mit-b3',
                 num_classes=1,
                 height=224,
                 width=224):
        """
        Initialize SegFormer for binary semantic segmentation with fixed resolution

        Args:
            pretrained_model_name (str): Pretrained SegFormer backbone
            num_classes (int): Number of classes (1 for binary segmentation)
            height (int): Input and output height
            width (int): Input and output width
        """
        super().__init__()

        # Load pretrained configuration
        config = SegformerConfig.from_pretrained(pretrained_model_name)

        # Modify the number of classes in the configuration
        config.num_labels = num_classes

        # Load pretrained SegFormer model with modified configuration
        self.segformer = SegformerForSemanticSegmentation.from_pretrained(
            pretrained_model_name,
            config=config
        )
        # Store input dimensions
        self.height = height
        self.width = width


    def freeze_backbone(self, freeze=True):
        """
        Optionally freeze backbone layers to prevent overfitting

        Args:
            freeze (bool): Whether to freeze backbone parameters
        """
        if freeze:
            for param in self.segformer.segformer.parameters():
                param.requires_grad = False

    def forward(self, x):
        """
        Forward pass for binary semantic segmentation

        Args:
            x (torch.Tensor): Input tensor of shape (batch, 3, height, width)

        Returns:
            torch.Tensor: Segmentation mask of shape (batch, 1, height, width)
        """
        # Validate input shape
        if len(x.shape) != 4 or x.shape[1] != 3 or x.shape[2] != self.height or x.shape[3] != self.width:
            raise ValueError(f"Expected input shape (batch, 3, {self.height}, {self.width}), got {x.shape}")

        # Get segmentation logits
        outputs = self.segformer(pixel_values=x)

        # Extract logits and ensure they match input resolution
        logits = outputs.logits

        # Resize logits to match input resolution using bilinear interpolation
        if logits.shape[-2:] != (self.height, self.width):
            logits = F.interpolate(
                logits,
                size=(self.height, self.width),
                mode='bilinear',
                align_corners=False
            )

        return logits


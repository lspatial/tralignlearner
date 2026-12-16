import torch
import torch.nn as nn


class ResidualConvProjection(nn.Module):
    """
  The ResidualConvProjection class implements an input alignment module using a series of
  residual convolutional blocks. This module is designed to transform input feature maps  into a
  target space while preserving critical features through deep residual learning.

  Key Features:
    Initial Projection: A convolutional layer (initial_proj) reduces the input's spatial resolution or adjusts the number of channels.
    This is followed by batch normalization (initial_bn) and activation (ReLU).
    Residual Blocks: A sequence of ResidualBlock modules, each increasing the number of feature
    channels by a specified growth factor.
    These blocks enable deeper feature learning while maintaining gradient flow through skip connections.
    Final Projection: The output from the residual layers is passed through a Conv2d layer (
    final_proj) to adjust the channel count to the desired number.

    An additional convolution layer (final_residual) generates a 1-channel residual feature map
    that acts as  a supplementary output, e.g., for tasks like semantic segmentation.

    Attributes:
        initial_proj (nn.Conv2d): Initial convolutional projection layer
        initial_bn (nn.BatchNorm2d): Batch normalization for initial projection
        layers (nn.ModuleList): Sequence of residual blocks for feature transformation
        final_proj (nn.Conv2d): Final projection to output channels
        final_bn (nn.BatchNorm2d): Batch normalization for final projection
        final_residual (nn.Conv2d): Optional residual link projection


    """
    def __init__(self,
                 in_channels,
                 out_channels,
                 kernel_size=3,
                 base_channels=64,
                 num_layers=4,
                 growth_factor=2):
        """
        Residual Convolutional Projection Transformation

        Args:
        - in_channels: Number of input channels
        - out_channels: Number of output channels
        - kernel_size: Size of the convolutional kernels
        - base_channels: Initial number of channels
        - num_layers: Number of residual blocks
        - growth_factor: Channel multiplication factor between layers
        """
        super().__init__()

        # Initial projection
        self.initial_proj = nn.Conv2d(in_channels, base_channels,
                                      kernel_size=kernel_size, stride=1,
                                      padding=kernel_size//2, bias=False)
        self.initial_bn = nn.BatchNorm2d(base_channels)
        self.relu = nn.ReLU(inplace=True)

        # Residual blocks
        self.layers = nn.ModuleList()
        current_channels = base_channels

        for i in range(num_layers):
            # Create residual block
            block = ResidualBlock(
                current_channels,
                current_channels * growth_factor
            )

            self.layers.append(block)
            current_channels *= growth_factor

        # Final projection to desired output channels
        self.final_proj = nn.Conv2d(current_channels, out_channels,
                                    kernel_size=1, stride=1, bias=False)
        self.final_bn = nn.BatchNorm2d(out_channels)
        self.final_shortcut = nn.Conv2d(out_channels,1,
                                    kernel_size=1, stride=1, bias=False)

    def forward(self, x):
        """
        Forward pass through residual projection transform

        Args:
        - x: Input tensor of shape (batch, in_channels, height, width)

        Returns:
        - Transformed tensor of shape (batch, out_channels, height, width)
        """
        # Initial projection
        x = self.initial_proj(x)
        xini = self.initial_bn(x)
        x = self.relu(xini)

        # Pass through residual blocks
        for layer in self.layers:
            x = layer(x)

        # Final projection to output channels
        x = self.final_proj(x)
        x = self.final_bn(x)
        x = self.relu(x)
        reslink=self.final_shortcut(x)
        return x,reslink


class ResidualBlock(nn.Module):
    """
    A fundamental residual learning block that enables deeper network input-aligned training
    through identity skip connections, particularly for the Transformer-based pretrained model.

    This block implements the core mechanism of residual learning:
    1. Convolutional transformation path
    2. Identity or projection-based skip connection
    3. Element-wise addition of transformed features and skip connection
    4. Non-linear activation

    Key features:
    - Handles different input and output channel dimensions
    - Supports stride adjustments for downsampling
    - Mitigates vanishing gradient problem in deep networks

    """
    def __init__(self, in_channels, out_channels,  kernel_size=3,stride=1):
        """
        Residual Block with optional stride

        Args:
        - in_channels: Number of input channels
        - out_channels: Number of output channels
        - stride: Convolution stride
        """
        super().__init__()

        # Convolution path
        self.conv_path = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size,
                      stride=stride, padding=kernel_size//2, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=kernel_size,
                      stride=1, padding=kernel_size//2, bias=False),
            nn.BatchNorm2d(out_channels)
        )

        # Residual connection
        self.residual_connection = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.residual_connection = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1,
                          stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        """
        Forward pass with residual connection

        Args:
        - x: Input tensor

        Returns:
        - Transformed tensor
        """
        residual = self.residual_connection(x)
        out = self.conv_path(x)

        # Residual addition
        out += residual
        out = self.relu(out)

        return out

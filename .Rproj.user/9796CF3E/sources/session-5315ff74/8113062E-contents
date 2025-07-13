import numpy as np
import torch
#from medpy import metric
import torch.nn as nn
#from PIL import Image
#from torchvision import transforms
#import SimpleITK as sitk
#from scipy.ndimage import zoom
from torch.nn import functional as F 

#PyTorch
class DiceBCELoss(nn.Module):
    """
 A loss function that combines Dice Loss and Binary Cross-Entropy Loss.

    This class integrates two commonly used loss functions for binary segmentation tasks: Dice Loss and Binary Cross-Entropy Loss.
    The combined loss is useful for tasks where both segmentation accuracy (Dice coefficient) and pixel-wise classification accuracy
    (Binary Cross-Entropy) are important.

    Arguments:
        weight (float, optional): A weight factor to scale the contribution of Dice Loss.
                                   If None, the default behavior does not apply any scaling to the Dice Loss.
    """
    def __init__(self, weight=1):
        """
        initialize the dice loss.
        Args:
            weight (float): the weight of dice loss.
        """
        super(DiceBCELoss, self).__init__()
        self.weight = weight

    def forward(self, inputs, targets, smooth=1):
        
        #comment out if your model contains a sigmoid or equivalent activation layer
        inputs = F.sigmoid(inputs)       
        
        #flatten label and prediction tensors
        inputs = inputs.contiguous().view(-1)
        targets = targets.contiguous().view(-1)
        
        intersection = (inputs * targets).sum()                            
        dice_loss = 1 - (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)  
        BCE = F.binary_cross_entropy(inputs, targets, reduction='mean')
        if self.weight is not None:
            Dice_BCE = BCE + self.weight*dice_loss
        else:
            Dice_BCE = BCE
        return Dice_BCE
  
  #PyTorch
class DiceBLoss(nn.Module):
    def __init__(self, weight=None, size_average=True):
        super(DiceBLoss, self).__init__()

    def forward(self, inputs, targets, smooth=1):
        
        #comment out if your model contains a sigmoid or equivalent activation layer
        inputs = F.sigmoid(inputs)       
        
        #flatten label and prediction tensors
        inputs = inputs.view(-1)
        targets = targets.view(-1)
        
        intersection = (inputs * targets).sum()                            
        dice = (2.*intersection + smooth)/(inputs.sum() + targets.sum() + smooth)  
        
        return 1 - dice

class DiceLoss(nn.Module):
    def __init__(self, n_classes):
        super(DiceLoss, self).__init__()
        self.n_classes = n_classes

    def _one_hot_encoder(self, input_tensor):
        tensor_list = []
        for i in range(self.n_classes):
            temp_prob = input_tensor == i  # * torch.ones_like(input_tensor)
            tensor_list.append(temp_prob.unsqueeze(1))
        output_tensor = torch.cat(tensor_list, dim=1)
        return output_tensor.float()

    def _dice_loss(self, score, target):
        target = target.float()
        smooth = 1e-5
        intersect = torch.sum(score * target)
        y_sum = torch.sum(target * target)
        z_sum = torch.sum(score * score)
        loss = (2 * intersect + smooth) / (z_sum + y_sum + smooth)
        loss = 1 - loss
        return loss

    def forward(self, inputs, target, weight=None, softmax=False):
        if softmax:
            inputs = torch.softmax(inputs, dim=1)
        target = self._one_hot_encoder(target)
        if weight is None:
            weight = [1] * self.n_classes

        assert inputs.size() == target.size(), 'predict {} & target {} shape do not match'.format(inputs.size(), target.size())
        class_wise_dice = []
        loss = 0.0
        for i in range(0, self.n_classes):
            dice = self._dice_loss(inputs[:, i], target[:, i])
            class_wise_dice.append(1.0 - dice.item())
            loss += dice * weight[i]
        return loss / self.n_classes

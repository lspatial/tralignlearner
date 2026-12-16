from typing import List, Tuple, Iterable
import argparse
import torch
import torch.nn as nn

class LoRALayerWrapper(nn.Module):
    def __init__(self, base_module: nn.Module, lora_rank: int, gpu:int):
        super().__init__()

        self.base_module = base_module
        self.gpu = gpu

        ###
        ### Set up your LoRA-augmented layer here.
        ### You should initialize your parameters so that the residual matrix AB^T is zero,
        ###     but be careful how you do this (i.e., make sure you eventually get
        ###     non-zero gradients to both matrices during fine-tuning)!
        ### For randomly initializing the parameters, use torch.randn.
        ### Note: you should use nn.Parameter to wrap your parameters so that they are registered as
        ### learnable.
        ### Initialization hint: what do the gradients look like after 1 and 2 steps of fine-tuning
        ###     if you initialize both A and B to zero? What about if just one is zero?
        ###
        self.lora_A, self.lora_B = None, None
        ## YOUR CODE HERE, complete for Q2.2b
        mid = lora_rank//2
        A = torch.randn(self.base_module.weight.shape[0], lora_rank)
        A[:,mid:] = 0
        B = torch.randn(self.base_module.weight.shape[1], lora_rank)
        B[:,:mid] = 0
        self.lora_A = nn.Parameter(A)
        self.lora_B = nn.Parameter(B)
        #assert False, "Complete this for Q2.2b"

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_module(x)  # The output of the pre-trained module.
        ### Perform the forward pass of your LoRA-augmented layer here.
        ### Note: you don't need to ever explicitly construct the matrix AB^T.
        ### Hint: matrix multiplication is associative.
        ###
        ## YOUR CODE HERE, complete for Q2.2b

        device = torch.device('cuda:' + str(self.gpu))
        # print(device)

        low_rank_weights = torch.matmul(self.lora_B, self.lora_A.T)
        low_rank_weights = low_rank_weights.to(device)
        x_reshaped = x.contiguous().view(-1, x.shape[-1])
        loras_out = torch.matmul(x_reshaped, low_rank_weights)
        loras_out = loras_out.contiguous().view(x.shape[0], x.shape[1], -1)
        return base_out + loras_out
        #assert False, "Complete this for Q2.2b"
        #pass


def parameters_to_fine_tune(model: nn.Module, mode: str) -> Iterable[nn.Parameter]:
    """
    Select the parameters in `model` that should be fine-tuned in mode `mode`.

    For every mode except "all", the model is going to be GPT-2 (transformers.GPT2LMHeadModel).
    We encourage you to print the model architecture (e.g. by placing a PDB breakpoint and doing
    `print(model)`), and identifying where the model layers are located.

    Note: this function only returns the list of parameters to fine tune. It doesn't change the
    `requires_grad` component of any parameters, and you should not touch that in this assignment!

    Args:
      model: the model we're fine-tuning
      mode: the fine-tuning mode we're using; may be 'all', 'last', 'first',
        'middle', or 'loraN' (where N is an integer)

    Returns:
      A list of nn.Parameters of `model` that should be fine-tuned in the given
        fine-tuning mode.
    """
    parameters_to_fine_tune: List[nn.Parameter] = None
    if mode == "all":
        for param in model.parameters():
            if parameters_to_fine_tune is None:
                parameters_to_fine_tune=[param]
            else:
                parameters_to_fine_tune.append(param)
    elif mode == "swin_unet_output":
        flag = 'swin_unet.output'
        pnames = [n[0] for n in model.named_parameters() if n[0].startswith(flag)]
        for k,v in model.named_parameters():
            if k in pnames:
                if parameters_to_fine_tune is None:
                    parameters_to_fine_tune=[v]
                else:
                    parameters_to_fine_tune.append(v)
    elif mode == "swin_unet_decoder":
        flag1 = 'swin_unet.layers_up'
        flag2 = 'swin_unet.concat_back_dim'
        flag3 = 'swin_unet.norm'
        flag4 = 'swin_unet.norm_up'
        flag5 = 'swin_unet.up'
        pnames = [n[0] for n in model.named_parameters() if n[0].startswith(flag1 or flag2 or flag3 or flag4 or flag5)]
        for k,v in model.named_parameters():
            if k in pnames:
                if parameters_to_fine_tune is None:
                    parameters_to_fine_tune=[v]
                else:
                    parameters_to_fine_tune.append(v)
    elif mode == "segformer_decoder":
        flag ='decode'
        pnames = [n[0] for n in model.named_parameters() if n[0].startswith(flag)]
        for k,v in model.named_parameters():
            if k in pnames:
                if parameters_to_fine_tune is None:
                    parameters_to_fine_tune=[v]
                else:
                    parameters_to_fine_tune.append(v)
    elif mode == "segformer_output":
        flag = 'decode_head.classifier'
        pnames = [n[0] for n in model.named_parameters() if n[0].startswith(flag)]
        for k, v in model.named_parameters():
            if k in pnames:
                if parameters_to_fine_tune is None:
                    parameters_to_fine_tune = [v]
                else:
                    parameters_to_fine_tune.append(v)
    else:
        parameters_to_fine_tune = model.parameters()
    return parameters_to_fine_tune

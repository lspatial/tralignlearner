import argparse
import os
import random
import torch
import torch.backends.cudnn as cudnn
from sympy.physics.vector import outer
from buildargs import build_parser
from model.pre_swinunet import preSwinUnet
from model.swin_transformer_config import get_config
import numpy as np
from data.dataset import traincls_dataset
from trainer import trainer
import torch.optim as optim
from tensorboardX import SummaryWriter
import time
import sys
from data.datamapping import split_dset
from data.datamapping import deftargetdirs
import gc 
from util.utilinfo import saveargs, loadData, calTime

def add_swinunet_args(parser):
    parser.add_argument('--cfg', type=str,
                        default='/sdb/tfpretrained/swinunet/swin_tiny_patch4_window7_224_lite.yaml',
                        metavar="FILE", help='path to config file')

def configArgs(extra_args_fn=None, argv=None):
    """
    General entry point.
    extra_args_fn: optional callable(parser) that adds task-specific arguments.
    argv: optional list of strings (defaults to sys.argv[1:]); handy for testing.
    """
    parser = build_parser()
    if extra_args_fn is not None:
        extra_args_fn(parser)
    args = parser.parse_args(argv)
    config = get_config(args)          # your existing function
    return args, config


def maintrain():
    """
    Orchestrates the entire machine learning training workflow for the input-aligned Swin Unet
    model (two stages).

    Two-Stage Training Process:
    Stage One: Partial Model Optimization
    - Optimize specific model components while freezing base parameters
    - Focus on input alignment module, decoder, or linear probing layers
    - Selectively train a subset of model parameters

    Stage Two: Full Model Fine-tuning
    - Optimize all model parameters
    - Utilize the pretrained model from Stage One as initialization
    - Comprehensive model refinement

    This approach involves running the program twice with different parameter configurations to
    generate the final predictions.

    This function handles the complete training process, including:
    - Parsing configuration arguments
    - Setting up reproducibility
    - Initializing the model with optional pretraining
    - Configuring the optimizer
    - Loading datasets
    - Preparing training parameters
    - Executing the training process

    The function supports various configuration options such as:
    - Selecting land classification target
    - Choosing input alignment method
    - Linear probing
    - Gradient clipping
    - Deterministic training mode

    Key steps:
    1. Parse and configure arguments
    2. Set up computational environment (CUDA settings)
    3. Load or initialize the Swin Unet model
    4. Select and configure optimizer
    5. Load training and testing datasets
    6. Apply gradient clipping
    7. Execute training via the trainer function
    8. Track and report total training time

    Note:
    - Configuration is managed through command-line arguments
    - No direct input arguments; uses `configArgs()` for setup
    - Saves model snapshots and arguments to specified output directories

    Returns:
        None: Trains the model and saves results to predefined directories
    """
    start_time = time.time()
    args, config = configArgs(extra_args_fn=add_swinunet_args)
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    landclass=args.target_land
    pretrained_file=args.pretrained_file
    pretrained_base_file=args.pretrained_base_file
    origin_input_dim=args.origin_input_dim
    input_align_way=args.input_align_way
    linear_probing=args.linear_probing
    learn_para=args.learn_para
    output_root=args.output_root
    clip_value = args.clip_value
    clip_norm = args.clip_norm
    duty_flag = args.duty_flag
    if duty_flag is None:
        duty_flag=landclass
        if pretrained_file is None and pretrained_base_file is None:
            duty_flag+='_nopretrain'
        else:
            duty_flag += '_pretrain'
        if input_align_way is not None:
            duty_flag +='_inputalign_'+input_align_way
        if args.linear_probing:
            duty_flag +='_lp'
        duty_flag+='_'+learn_para
        
    targetpath,snapshot_path,_=deftargetdirs(output_root, duty_flag)
    saveargs(args,targetpath) 
    if args.batch_size != 24 and args.batch_size % 6 == 0:
        args.base_lr *= args.batch_size / 24
    gpu = args.gpu
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = None
    if gpu >=0:
        device = torch.device('cuda:' + str(gpu))
    if pretrained_file is not None:
        model = torch.load(pretrained_file,map_location=device,weights_only=False)
    else:
        model = preSwinUnet(config, num_classes=args.num_classes, inalignway=input_align_way,\
                      npreslayer=args.npreslayer,growth_factor=args.growth_factor,basechannel=args.basechannel_inres,\
                      oinchannel=origin_input_dim, linear2prb=linear_probing,\
                       kernel_size=args.kernel_size,shortcut=args.use_shortcut)
        model.to(device)
        if pretrained_base_file is not None:
            model.load_from(pretrained_base_file, device)
    if args.optimizer=='sgd':
      optimizer = optim.SGD(model.parameters2opt(mode=learn_para), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)  
    elif args.optimizer=='adam':
      optimizer = optim.Adam(model.parameters2opt(mode=learn_para), lr=args.base_lr)  
    trainfl,testfl=split_dset(args.data_root, train_ratio=args.split, seed=args.split_seed,image_ext=args.image_ext,
                              label_ext=args.label_ext)
    train_dataset, test_dataset = loadData(args.data_root, args.data_root, trainfl, testfl,image_ext=args.image_ext,
           label_ext=args.label_ext, image_size=args.image_size, label_map_fl=args.colormap_fl, isagument=args.augment,unknown_label=args.unknown_label)
    if clip_value is not None:
        for p in model.parameters():
            if p.requires_grad:
                if p.requires_grad: p.register_hook(lambda grad: torch.clamp(grad, -clip_value, clip_value))
    # Clip gradients by norm
    if clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
    trainer(args, model, optimizer, clip_value = clip_value, snapshot_path=snapshot_path,
                train_dset=train_dataset,test_dset=test_dataset,targetpath=targetpath,device=device)
    calTime(start_time)

if __name__ == "__main__":
    maintrain()
    torch.cuda.empty_cache()
    gc.collect()


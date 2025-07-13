import argparse
import os
import random
import torch
import torch.backends.cudnn as cudnn
from sympy.physics.vector import outer

from model.pre_swinunet import preSwinUnet
from model.swin_transformer_config import get_config
import numpy as np
from data.dataset import traincls_dataset
from trainer import trainer
import torch.optim as optim
from tensorboardX import SummaryWriter
import time
import sys
from data.datamapping import land2folder
from data.datamapping import deftargetdirs
import gc 
from util.utilinfo import saveargs, loadData, calTime

def configArgs():
    """
    Configure and parse command-line arguments for the input-aligned Swin UNet training process.

    This function establishes a comprehensive argument parser for a specialized machine learning
    training workflow, specifically designed for the input-aligned Swin UNet architecture.
    The parser enables fine-grained configuration of:
    - Input alignment strategies for transfer learning
    - Land use classification model parameters
    - Training methodology and optimization techniques

    Comprehensive Configuration Scope:
    - Precise model input transformation and alignment
    - Flexible transfer learning parameter strategies
    - Granular control over training hyperparameters
    - Reproducibility and experimental tracking mechanisms
    - Hardware-specific performance optimizations

    Configuration Domains:
    1. Input Transformation Parameters
    2. Transfer Learning Configurations
    3. Model Architectural Specifications
    4. Training Dynamics and Optimization
    5. Computational Resource Management
    6. Experimental Monitoring and Reproducibility

    Returns:
        tuple: A parsed configuration namespace and associated configuration object,
               enabling comprehensive control over the input-aligned Swin UNet training experiment.
    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_land', type=str,
                        default='cultivate', help='target land use class')
    parser.add_argument('--pretrained_file', type=str,
                        default=None, help='Pretrained model file: default: no protrained')
    parser.add_argument('--pretrained_base_file', type=str,
                        default=None, help='Pretrained base model file: default: no protrained')
    parser.add_argument('--input_align_way', type=str,
                        default=None, help='Add input alignment (conv2d:linear:mconvres:None; default: None)')
    parser.add_argument('--npreslayer', type=int,
                        default=1, help='Set number of residual block layers in the mconvres inalignment; default: 1') 
    parser.add_argument('--basechannel_inres', type=int,
                        default=3, help='Set number of channels in residual block of the mconvres inalignment; default: 3')                         
    parser.add_argument('--linear_probing', action='store_true',
                        help='Just learn linear probing (plus or no input alignment)?')
    parser.add_argument('--learn_para', type=str,
                        default='all', help='How to learn? all:inalign:inalign_lprobe:lprobe:decoder:inalign_decoder, default:all')
    parser.add_argument('--output_root', type=str,
                        default='/tmp', help='Root path fot the duty training')
    parser.add_argument('--duty_flag', type=str,
                        default=None, help='Duty name as the key of the duty target sub_path')
    parser.add_argument('--origin_input_dim', type=int,
                        default=3, help='The number of channels of the original input image')
    parser.add_argument('--pre_input_dim', type=int,
                        default=3, help='The number of channels of the pretrained model')                        
    parser.add_argument('--clip_value', type=float,
                        default=None, help='Clip value for gradient clipping')
    parser.add_argument('--clip_norm', type=float,
                        default=None, help='Clip norm for gradient clipping')
    parser.add_argument('--gpu', type=int, default=0, help='Gpu index. (Default 0)')
    parser.add_argument('--optimizer', type=str, 
                        default='sgd', help='Optimizer. (Default sgd)')

    parser.add_argument('--num_classes', type=int,
                        default=1, help='output channel of network')  # 分类类别
    parser.add_argument('--max_epochs', type=int,
                        default=3, help='maximum epoch number to train')  # 最大迭代次数
    parser.add_argument('--batch_size', type=int,
                        default=24, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--base_lr', type=float, default=0.01,
                        help='learning rate')  # 学习率
    parser.add_argument('--img_size', type=int,
                        default=224, help='input patch size of network input')  # 图像大小
    parser.add_argument('--seed', type=int,
                        default=1, help='random seed')  # 随机种子
    parser.add_argument('--cfg', type=str,
                        default='/adt_ai/transferlearn_pretrained/swinunet/swin_tiny_patch4_window7_224_lite.yaml',
                        metavar="FILE", help='path to config file')
    parser.add_argument('--resume', help='resume from checkpoint')
    parser.add_argument('--accumulation-steps', type=int, help="gradient accumulation steps")
    parser.add_argument('--use-checkpoint', action='store_true',
                        help="whether to use gradient checkpointing to save memory")
    parser.add_argument('--amp-opt-level', type=str, default='O1', choices=['O0', 'O1', 'O2'],
                        help='mixed precision opt level, if O0, no amp is used')
    parser.add_argument('--tag', help='tag of experiment')
    parser.add_argument('--eval', action='store_true', help='Perform evaluation only')
    parser.add_argument('--throughput', action='store_true', help='Test throughput only')
    parser.add_argument('--deterministic', type=int, default=1,
                        help='whether use deterministic training')
    parser.add_argument(
        "--opts",
        help="Modify config options by adding 'KEY VALUE' pairs. ",
        default=None,
        nargs='+',
    )
    parser.add_argument('--zip', action='store_true', help='use zipped dataset instead of folder dataset')
    parser.add_argument('--cache-mode', type=str, default='part', choices=['no', 'full', 'part'],
                        help='no: no cache, '
                             'full: cache all data, '
                             'part: sharding the dataset into nonoverlapping pieces and only cache one piece')
    args = parser.parse_args()
    config = get_config(args)
    return args,config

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
    args, config = configArgs()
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
    args.num_classes = 1
    gpu = args.gpu
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = None
    if gpu >=0:
        device = torch.device('cuda:' + str(gpu))
    if pretrained_file is not None:
        model = torch.load(pretrained_file,map_location=device)
    else:
        model = preSwinUnet(config, num_classes=1, inalignway=input_align_way,\
                      npreslayer=args.npreslayer,basechannel=args.basechannel_inres,\
                      oinchannel=origin_input_dim, linear2prb=linear_probing)
        model.to(device)
        if pretrained_base_file is not None:
            model.load_from(pretrained_base_file, device)
    if args.optimizer=='sgd':
      optimizer = optim.SGD(model.parameters2opt(mode=learn_para), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)  
    elif args.optimizer=='adam':
      optimizer = optim.Adam(model.parameters2opt(mode=learn_para), lr=args.base_lr)
    trainpath,testpath,trainfl,testfl=land2folder(landclass)
    train_datatset, test_datatset = loadData(trainpath, testpath, trainfl, testfl)
    if clip_value is not None:
        for p in model.parameters():
            if p.requires_grad:
                if p.requires_grad: p.register_hook(lambda grad: torch.clamp(grad, -clip_value, clip_value))
    # Clip gradients by norm
    if clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
    trainer(args, model, optimizer, clip_value = clip_value, snapshot_path=snapshot_path,
                train_dset=train_datatset,test_dset=test_datatset,targetpath=targetpath,device=device)
    calTime(start_time)

if __name__ == "__main__":
    maintrain()
    torch.cuda.empty_cache()
    gc.collect()


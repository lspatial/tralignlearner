import argparse
import os
import random
import torch
import torch.backends.cudnn as cudnn
from sympy.physics.vector import outer

import numpy as np
from data.dataset import traincls_dataset
import segmentation_models_pytorch as smp
from model.gunet import UNet

from trainer import trainer
import torch.optim as optim
from tensorboardX import SummaryWriter
import time
import sys
from data.datamapping import land2folder
from data.datamapping import deftargetdirs
import gc
import torch.nn.utils as nn_utils
from util.utilinfo import saveargs, loadData, calTime

def configArgs():
    """
    Defines and parses the command-line arguments for the program.

    This function uses `argparse` to define various configuration parameters for the program.
    The arguments include options for model paths, training parameters, optimization settings, and more.
    These arguments allow the user to customize the behavior of the program via the command line.

    Returns:
        argparse.Namespace: The configuration parameters as a namespace object, containing all the parsed arguments.

    """
    parser = argparse.ArgumentParser()
    parser.add_argument('--target_land', type=str,
                        default='cultivate', help='target land use class')
    parser.add_argument('--pretrained_file', type=str,
                        default=None, help='Pretrained model file: default: no protrained')
    parser.add_argument('--pretrained_base_file', type=str,
                        default=None, help='Pretrained base model file: default: no protrained')

    parser.add_argument('--learn_para', type=str,
                        default='all',
                        help='How to learn? all:inalign:inalign_lprobe:lprobe:decoder:inalign_decoder, default:all')
    parser.add_argument('--output_root', type=str,
                        default='d:/tmp', help='Root path fot the duty training')
    parser.add_argument('--duty_flag', type=str,
                        default=None, help='Duty name as the key of the duty target sub_path')
    parser.add_argument('--input_dim', type=int,
                        default=3, help='The number of channels of the input data')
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
    parser.add_argument('--deterministic', type=int, default=1,
                        help='whether use deterministic training')
    args = parser.parse_args()
    return args

def maintrain():
    """
  Main training function for the baseline UNet model.

    This function initializes and configures the training process for the UNet model. It includes setting up
    training parameters, configuring optimization settings, and handling data loading.
    Additionally, it includes options for gradient clipping and deterministic training
    behavior. The function then calls the `trainer` function to start the training
    and saves the results in specified directories.

    Args:
        No direct arguments; configuration is done via command-line arguments and `configArgs()` function.

    Returns:
        None: The function trains the model and saves results to specific directories as defined by the `trainer.py` file.

    Workflow:
        - Initializes the model, optimizer, and training parameters.
        - Loads training and testing data.
        - Configures gradient clipping by clip values or clip norm if required.
        - Begins the training process using the `trainer` function.
    """
    start_time = time.time()
    args = configArgs()
    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True
    landclass = args.target_land
    pretrained_file = args.pretrained_file
    pretrained_base_file = args.pretrained_base_file
    learn_para = args.learn_para
    output_root = args.output_root
    clip_value = args.clip_value
    clip_norm = args.clip_norm
    duty_flag = args.duty_flag
    if duty_flag is None:
        duty_flag = landclass
        if pretrained_file is None and pretrained_base_file is None:
            duty_flag += '_nopretrain'
        else:
            duty_flag += '_pretrain'
        duty_flag += '_' + learn_para

    targetpath, snapshot_path, _ = deftargetdirs(output_root, duty_flag)
    saveargs(args, targetpath)
    if args.batch_size != 24 and args.batch_size % 6 == 0:
        args.base_lr *= args.batch_size / 24
    args.num_classes = 1
    gpu = args.gpu
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)
    device = None
    if gpu >= 0:
        device = torch.device('cuda:' + str(gpu))
    if pretrained_file is not None:
        model = torch.load(pretrained_file, map_location=device)
    else:
        model = UNet(3, 1, encoders=[16, 32, 64, 128, 256, 512, 1024, 2048], bilinear=True)
        model.to(device)
        if pretrained_base_file is not None:
            model.load_from(pretrained_base_file, device)
    if args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    elif args.optimizer == 'adam':
        optimizer = optim.AdamW(model.parameters(), lr=args.base_lr)
    trainpath, testpath, trainfl, testfl = land2folder(landclass)
    train_datatset, test_datatset = loadData(trainpath, testpath, trainfl, testfl)
    # Clip gradient by clip value
    if clip_value is not None:
        for p in model.parameters():
            if p.requires_grad:
                if p.requires_grad: p.register_hook(lambda grad: torch.clamp(grad, -clip_value, clip_value))
    # Clip gradients by norm
    if clip_norm is not None:
        nn_utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
    trainer(args, model, optimizer, clip_value=clip_value, snapshot_path=snapshot_path,
            train_dset=train_datatset, test_dset=test_datatset, targetpath=targetpath, device=device)
    calTime(start_time)


if __name__ == "__main__":
    maintrain()
    torch.cuda.empty_cache()
    gc.collect()


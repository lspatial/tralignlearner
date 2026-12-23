import argparse
from html import parser

def build_parser(parser=None):
    """
    Configure and parse command-line arguments for the input-aligned training process.

    This function establishes a comprehensive argument parser for a specialized machine learning
    training workflow, specifically designed for the input-aligned model architecture.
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
               enabling comprehensive control over the input-aligned model training experiment.
    """
    if parser is None:
        parser = argparse.ArgumentParser()
    parser.add_argument('--data_root', type=str,
                        default='/sde/samples_border_0/forest_land/scheme0', help='Root directory for the dataset')
    parser.add_argument('--colormap_fl', type=str,
                        default=None, help='Colormap file')
    parser.add_argument('--unknown_label', type=int,
                        default=0, help='Default label integer for unknown class')    
    parser.add_argument('--image_size', type=int,
                        default=224, help='image size')    
    parser.add_argument('--image_ext', type=str,
                        default='.npz', help='Ending extension name for training sample file')
    parser.add_argument('--label_ext', type=str,
                        default='.npz', help='Ending extension name for testing sample file')    
    parser.add_argument('--split', type=float,
                        default=0.66, help='Ratio for splitting the dataset into train and test')
    parser.add_argument('--split_seed', type=int,
                        default=1, help='Seed for random splitting of the dataset')
    parser.add_argument( "--target_land", nargs="+", type=str, default=["cultivated"], 
                         help="Target land use class(es), e.g., --target_land cultivated commercial",)
    parser.add_argument('--pretrained_file', type=str,
                        default=None, help='Pretrained model file: default: no protrained')
    parser.add_argument('--pretrained_base_file', type=str,
                        default=None, help='Pretrained base model file: default: no protrained')
    parser.add_argument('--input_align_way', type=str,
                        default=None, help='Add input alignment (conv2d:linear:mconvres:None; default: None)')
    parser.add_argument('--growth_factor', type=int,
                        default=2, help='MRCB growth factor; default: 1')     
    parser.add_argument('--npreslayer', type=int,
                        default=1, help='Set number of residual block layers in the mconvres inalignment; default: 1') 
    parser.add_argument('--basechannel_inres', type=int,
                        default=3, help='Set number of channels in residual block of the mconvres inalignment; default: 3')                         
    parser.add_argument('--use_shortcut', type=lambda s: s.lower() == 'true', default=True,
                        help='true/false')
    parser.add_argument('--linear_probing', action='store_true',
                        help='Just learn linear probing (plus or no input alignment)?')
    parser.add_argument('--learn_para', type=str,
                        default='all', help='How to learn? all:inalign:inalign_lprobe:lprobe:decoder:inalign_decoder, default:all')
    parser.add_argument('--output_root', type=str,
                        default='/tmp', help='Root path fot the duty training')
    parser.add_argument('--duty_flag', type=str,
                        default='', help='Duty name as the key of the duty target sub_path')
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
    parser.add_argument('--augment', action='store_true',
                        help="true meaning use of data augmentation for samples.(Default: False)")
    parser.add_argument('--num_classes', type=int,
                        default=1, help='output channel of network')  # 分类类别
    parser.add_argument('--max_epochs', type=int,
                        default=3, help='maximum epoch number to train')  # 最大迭代次数
    parser.add_argument('--batch_size', type=int,
                        default=24, help='batch_size per gpu')
    parser.add_argument('--n_gpu', type=int, default=1, help='total gpu')
    parser.add_argument('--base_lr', type=float, default=0.01,
                        help='learning rate')  # 学习率
    parser.add_argument('--lr_scheduler', type=str, default="polynomial", 
                        help='learning rate scheduler (linear:polynomial:exponential:cosine:fixed:None; default: polynomial)')
    parser.add_argument('--kernel_size', type=int, default=3, help='kernel size for convolutional layers in MConvRes blocks (default: 3)')
    parser.add_argument('--img_size', type=int,
                        default=224, help='input patch size of network input')  # 图像大小
    parser.add_argument('--seed', type=int,
                        default=1, help='random seed')  # 随机种子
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
    return parser 


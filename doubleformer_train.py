import gc
import random
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim

from buildargs import build_parser
from data.datamapping import split_dset, deftargetdirs
from model.pre_doubleswint import preDoubleTSwinT
from trainer import trainer
from util.utilinfo import saveargs, loadData, calTime


def configArgs(extra_args_fn=None, argv=None):
    """
    General entry point.
    extra_args_fn: optional callable(parser) that adds task-specific arguments.
    argv: optional list of strings (defaults to sys.argv[1:]); handy for testing.

    Unlike Swin-Unet, Double Swin T has no YAML config, so only `args` is returned.
    """
    parser = build_parser()
    if extra_args_fn is not None:
        extra_args_fn(parser)
    return parser.parse_args(argv)


def maintrain():
    """
    Orchestrates the training workflow for the input-aligned Double Swin T model (two stages).

    Stage One: partial optimization (input alignment / decoder / linear probe),
               backbone frozen as set by `--learn_para`.
    Stage Two: full fine-tuning (`--learn_para all`), initialized from Stage One.

    Run the program twice with different `--learn_para` settings.

    Note: `--pre_input_dim` must match the pretrained Double Swin T (13 bands), because it
    is the output channel count of the input alignment module.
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
    origin_input_dim = args.origin_input_dim
    input_align_way = args.input_align_way
    linear_probing = args.linear_probing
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
        if input_align_way is not None:
            duty_flag += '_inputalign_' + input_align_way
        if linear_probing:
            duty_flag += '_lp'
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
        # Stage 2: resume the full model saved by stage 1
        model = torch.load(pretrained_file, map_location=device)
    else:
        if pretrained_base_file is None:
            raise ValueError("--pretrained_base_file is required: preDoubleTSwinT builds its "
                             "backbone in load_from().")
        model = preDoubleTSwinT(inchannel=args.pre_input_dim, num_classes=1,
                                inalignway=input_align_way,growth_factor=args.growth_factor,
                                npreslayer=args.npreslayer, basechannel=args.basechannel_inres,
                                oinchannel=origin_input_dim, linear2prb=linear_probing,
                                kernel_size=args.kernel_size, shortcut=args.use_shortcut)
        model.load_from(pretrained_base_file, device)   # builds the backbone
        model.to(device)                                # then move everything (incl. inalign)

    params = model.parameters2opt(mode=learn_para)      # after load_from, before the optimizer
    if args.optimizer == 'sgd':
        optimizer = optim.SGD(params, lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    elif args.optimizer == 'adam':
        optimizer = optim.AdamW(params, lr=args.base_lr)
    else:
        raise ValueError(f"Unsupported optimizer: {args.optimizer}")
    trainfl,testfl=split_dset(args.data_root, train_ratio=args.split, seed=args.split_seed,image_ext=args.image_ext,
                              label_ext=args.label_ext)
    train_dataset, test_dataset = loadData(args.data_root, args.data_root, trainfl, testfl,image_ext=args.image_ext,
           label_ext=args.label_ext, image_size=args.image_size, label_map_fl=args.colormap_fl, isagument=args.augment,unknown_label=args.unknown_label)
    if clip_value is not None:
        for p in model.parameters():
            if p.requires_grad:
                p.register_hook(lambda grad: torch.clamp(grad, -clip_value, clip_value))
    if clip_norm is not None:
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

    trainer(args, model, optimizer, clip_value=clip_value, snapshot_path=snapshot_path,
            train_dset=train_dataset, test_dset=test_dataset, targetpath=targetpath,
            device=device)
    calTime(start_time)


if __name__ == "__main__":
    maintrain()
    torch.cuda.empty_cache()
    gc.collect()
import gc
import random
import time

import numpy as np
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim

from buildargs import build_parser
from data.datamapping import deftargetdirs, split_dset
from model.pre_vmunet import preVMUNet
from trainer import trainer
from util.utilinfo import saveargs, loadData, calTime


def add_vmunet_args(parser):
    # The original VMUNet script used AdamW as its default optimizer
    parser.set_defaults(optimizer='AdamW')


def configArgs(extra_args_fn=None, argv=None):
    """
    General entry point.
    extra_args_fn: optional callable(parser) that adds task-specific arguments.
    argv: optional list of strings (defaults to sys.argv[1:]); handy for testing.

    VMUNet has no YAML config (config=None), so only `args` is returned.
    """
    parser = build_parser()
    if extra_args_fn is not None:
        extra_args_fn(parser)
    return parser.parse_args(argv)


def maintrain():
    """
    Orchestrates the training workflow for the input-aligned VMUNet model (two stages).

    Stage One: partial optimization (input alignment / decoder / linear probe),
               backbone frozen as set by `--learn_para`.
    Stage Two: full fine-tuning (`--learn_para all`), initialized from Stage One.

    Run the program twice with different `--learn_para` settings.
    """
    start_time = time.time()
    args = configArgs(extra_args_fn=add_vmunet_args)

    if not args.deterministic:
        cudnn.benchmark = True
        cudnn.deterministic = False
    else:
        cudnn.benchmark = False
        cudnn.deterministic = True

    landclass = args.target_land
    if landclass == "garden_fields":
        landclass = "'garden fields'"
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

    # The original VMUNet script did NOT rescale base_lr by batch size
    # (that block was commented out), so it is omitted here as well.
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
        model = preVMUNet(config=None, num_classes=1, inalignway=input_align_way,
                          npreslayer=args.npreslayer, basechannel=args.basechannel_inres,
                          oinchannel=origin_input_dim, linear2prb=linear_probing,
                          kernel_size=args.kernel_size, shortcut=args.use_shortcut)
        model.to(device)
        if pretrained_base_file is not None:
            model.load_from(pretrained_base_file, device)   # loads into existing modules

    params = model.parameters2opt(mode=learn_para)
    if args.optimizer == 'sgd':
        optimizer = optim.SGD(params, lr=args.base_lr, momentum=0.9, weight_decay=0.0001)
    elif args.optimizer == 'adam':
        optimizer = optim.Adam(params, lr=args.base_lr)
    elif args.optimizer == 'AdamW':
        # Original VMUNet recipe: fixed lr=0.001 (ignores --base_lr)
        optimizer = optim.AdamW(params, lr=0.001, betas=(0.9, 0.999), eps=1e-8,
                                weight_decay=1e-2, amsgrad=False)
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
            train_dset=train_dataset, test_dset=test_dataset, batch_size=args.batch_size,
            targetpath=targetpath, device=device)
    calTime(start_time)


if __name__ == "__main__":
    maintrain()
    torch.cuda.empty_cache()
    gc.collect()
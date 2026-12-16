import gc
import random
import time

import numpy as np
import segmentation_models_pytorch as smp
import torch
import torch.backends.cudnn as cudnn
import torch.optim as optim

from buildargs import build_parser
from data.datamapping import  deftargetdirs, split_dset
from trainer import trainer
from util.utilinfo import saveargs, loadData, calTime


def configArgs(extra_args_fn=None, argv=None):
    """
    General entry point.
    extra_args_fn: optional callable(parser) that adds task-specific arguments.
    argv: optional list of strings (defaults to sys.argv[1:]); handy for testing.

    DeepLabV3+ has no YAML config, so only `args` is returned.
    """
    parser = build_parser()
    if extra_args_fn is not None:
        extra_args_fn(parser)
    return parser.parse_args(argv)


def defDeeplab3plus(encoder='resnet101', pretrained='imagenet', ncls=1,
                    activation='sigmoid', in_channels=3):
    return smp.DeepLabV3Plus(
        encoder_name=encoder,
        encoder_weights=pretrained,
        in_channels=in_channels,
        classes=ncls,
        activation=activation,
    )


def maintrain():
    """
    Training workflow for the baseline DeepLabV3+ model (no input alignment).

    Run with `--learn_para all`. `--pretrained_file` resumes a full saved model.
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
        model = defDeeplab3plus(in_channels=args.origin_input_dim)
        if pretrained_base_file is not None:
            # smp models have no `load_from`; load a state dict instead
            state = torch.load(pretrained_base_file, map_location=device)
            state = state.get("state_dict", state) if isinstance(state, dict) else state
            print(model.load_state_dict(state, strict=False))
        model.to(device)

    if args.optimizer == 'sgd':
        optimizer = optim.SGD(model.parameters(), lr=args.base_lr, momentum=0.9,
                              weight_decay=0.0001)
    elif args.optimizer == 'adam':
        optimizer = optim.AdamW(model.parameters(), lr=args.base_lr)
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

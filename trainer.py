import logging
import sys
import torch
import torch.nn as nn
import torch.optim as optim
from tensorboardX import SummaryWriter
from torch.utils.data import DataLoader
from metric.lossmetrics import DiceBCELoss
import torchmetrics
from metric.miou import ComputeIoU
import datetime
from torch.nn import functional as F
import pandas as pd
from typing import List
import os
import shutil
import numpy as np
from util.parameters_to_fine_tune import parameters_to_fine_tune
import torch.nn.utils as nn_utils

def cov2time(start,end):
  duration = end - start
  hour = duration.seconds//3600
  minute = duration.seconds//60
  second = duration.seconds % 60
  res=str(hour)+':'+ str(minute)+':'+str(second)
  return res

def trainer(args, model, optimizer, clip_value = None, clip_norm=None, snapshot_path=None,
                train_dset=None,test_dset=None,targetpath=None,device=None):
    """
     A general training function for baseline models (e.g., UNet, DeepLabV3+) and transformer-based
    pretrained models, supporting first- and second-stage training process.

    This function orchestrates the end-to-end training process, including data loading, model
    optimization, gradient clipping, loss computation, metric evaluation, and checkpointing.
    Metrics like mean IoU (mIoU), Dice coefficient, and accuracy are calculated during training
    and testing, and the best-performing model is saved.

    Args:
        args (argparse.Namespace): Parsed command-line arguments containing hyperparameters and settings.
        model (torch.nn.Module): The model to train.
        optimizer (torch.optim.Optimizer): The optimizer used for updating model parameters.
        clip_value (float, optional): Value for gradient clipping to prevent exploding gradients.
        clip_norm (float, optional): Maximum norm for gradient clipping by norm.
        snapshot_path (str, optional): Path to save logs and checkpoint files.
        train_dset (torch.utils.data.Dataset, optional): The dataset for training.
        test_dset (torch.utils.data.Dataset, optional): The dataset for testing/validation.
        targetpath (str, optional): Path to store training artifacts like model weights and metrics.
        device (torch.device, optional): Device (CPU/GPU) to execute training and evaluation.

    Returns:
        str: A message indicating that the training process is complete.

    """
    # Logging setup
    logging.basicConfig(filename=snapshot_path + "/log.txt", level=logging.INFO,
                        format='[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S')
    logging.getLogger().addHandler(logging.StreamHandler(sys.stdout))
    logging.info(str(args))

    # Hyperparameters and dataset preparation
    base_lr = args.base_lr
    print("The length of train set is: {}".format(len(train_dset)))
    print("The length of validation set is: {}".format(len(test_dset)))

    trainloader = torch.utils.data.DataLoader(dataset=train_dset, batch_size=24, shuffle=True,
                                              num_workers=0)
    test_loader = torch.utils.data.DataLoader(dataset=test_dset, batch_size=24, shuffle=False,
                                              num_workers=0)
    # Multi-GPU support
    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()

    # Metric initialization
    acc_t = torchmetrics.Accuracy(task='binary')
    dice = torchmetrics.Dice(average='micro')
    criterion = DiceBCELoss()
    criterion_gpu = criterion.to(device)

    writer = SummaryWriter(snapshot_path + '/log')

    # Training variables
    iter_num = 0
    show_time = 5
    hist = None
    max_epoch = args.max_epochs
    threshold = torch.tensor([0.5])
    max_iterations = args.max_epochs * len(trainloader)
    model_path = targetpath+'/model'

    # Log training configuration
    logging.info("{} iterations per epoch. {} max iterations ".format(len(trainloader), max_iterations))

    # Gradient clipping setup
    if clip_value is not None:
        for p in model.parameters():
            if p.requires_grad:
                if p.requires_grad: p.register_hook(lambda grad: torch.clamp(grad, -clip_value, clip_value))
    if clip_norm is not None:
        nn_utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)

    best_miou= -np.inf

    # Training loop
    for epoch_num in range(1,max_epoch + 1):
        print('Epoch ',epoch_num, ' ... ...')
        for image_batch, label_batch in trainloader:
            image_batch, label_batch = image_batch.to(device), label_batch.to(device)
            masks_pred = model(image_batch)
            masks_pred = masks_pred
            loss = criterion_gpu(masks_pred, label_batch.float())

            # Backpropagation
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Learning rate adjustment
            lr_ = base_lr * (1.0 - iter_num / max_iterations) ** 0.9
            if isinstance(optimizer, optim.SGD):
               for param_group in optimizer.param_groups:
                  param_group['lr'] = lr_

            iter_num = iter_num + 1
            writer.add_scalar('info/lr', lr_, iter_num)
            writer.add_scalar('info/total_loss', loss, iter_num)
            if (iter_num % 20)==0:
              logging.info('iteration %d : loss : %f' % (iter_num, loss.item()))

        # Evaluate metrics at specified intervals
        if epoch_num==1 or (epoch_num % show_time)==0:
            torch.cuda.empty_cache()
            masks_pred_all, true_masks_all = [], []
            compute_iou = ComputeIoU(2)
            print('     retrieve training metrics...... ')
            start = datetime.datetime.now()

            for tsample_img, mask in trainloader:
                tsample_img = tsample_img.to(device)
                true_masks = mask.to(device)
                masks_pred = model(tsample_img)
                masks_pred = masks_pred.cpu().detach()
                true_masks = true_masks.cpu().detach()
                masks_pred_all.append(masks_pred)
                true_masks_all.append(true_masks)
                del tsample_img, mask, true_masks, masks_pred
                torch.cuda.empty_cache()

            masks_pred_all = torch.cat(masks_pred_all)
            true_masks_all = torch.cat(true_masks_all)
            masks_pred_allF = F.sigmoid(masks_pred_all)
            masks_pred_all_cls = (masks_pred_allF >= threshold).float() * 1
            compute_iou(masks_pred_all_cls.numpy(), true_masks_all.numpy().astype(int))
            ious = compute_iou.get_ious()
            miou = compute_iou.get_miou()
            loss = criterion(masks_pred_all, true_masks_all.float()).numpy()
            acc = acc_t(masks_pred_all, true_masks_all).numpy()
            jaccard_t = torchmetrics.JaccardIndex(task='binary')
            jtt = jaccard_t(masks_pred_all_cls[:, None, :, :], true_masks_all[:, None, :, :]).numpy()
            end = datetime.datetime.now()

            # Training metrics
            print('Retrieving took about ', cov2time(start, end))
            print('Training metrics (random): loss:', loss, ',acc:', acc, ', jt:', jtt, ', miou:', miou, ',ious:', ious)

            masks_pred_all, true_masks_all = [], []
            print('     test metrics...... ')
            start = datetime.datetime.now()

            for tsample_img, mask in test_loader:
                tsample_img = tsample_img.to(device)
                true_masks = mask.to(device)
                masks_pred = model(tsample_img)
                masks_pred = masks_pred.cpu().detach()
                true_masks = true_masks.cpu().detach()
                masks_pred_all.append(masks_pred)
                true_masks_all.append(true_masks)
                del tsample_img, mask, true_masks, masks_pred
                torch.cuda.empty_cache()

            masks_pred_all = torch.cat(masks_pred_all)
            true_masks_all = torch.cat(true_masks_all)
            compute_iou = ComputeIoU(2)
            masks_pred_allF = F.sigmoid(masks_pred_all)
            masks_pred_all_cls = (masks_pred_allF >= threshold).float() * 1
            compute_iou(masks_pred_all_cls.numpy().astype(int), true_masks_all.numpy().astype(int))
            tious = compute_iou.get_ious()
            tmiou = compute_iou.get_miou()
            tloss = criterion(masks_pred_all, true_masks_all.float()).numpy()
            tacc = acc_t(masks_pred_all, true_masks_all).numpy()
            jaccard_t = torchmetrics.JaccardIndex(task='binary')
            tjtt = jaccard_t(masks_pred_all_cls[:, None, :, :], true_masks_all[:, None, :, :]).numpy()
            end = datetime.datetime.now()
            # Training and testing metrics
            print('Testing took about ', cov2time(start, end))
            print('Testing metrics: loss:', tloss, ',acc:', tacc, ', jt:', tjtt, ', miou:', tmiou, ',ious:',
                  tious)
            ametrics = pd.DataFrame(
                {'epoch': epoch_num, 'train_loss': loss, 'train_acc': acc, 'train_jt': jtt, 'train_miou': miou,
                 'train_iou_0': ious[0], 'train_iou_1': ious[1],
                 'test_loss': tloss, 'test_acc': tacc, 'test_jt': tjtt, 'test_miou': tmiou,
                 'test_iou_0': tious[0], 'test_iou_1': tious[1]}, index=[epoch_num])

            if hist is None:
                hist = ametrics
            else:
                hist = pd.concat([hist, ametrics], axis=0, ignore_index=True)

            if epoch_num >= 1 and best_miou<tmiou:
                # Log metrics and save best model
                best_miou = tmiou
                torch.save(model.state_dict(), model_path +'/model_statedict_best.pth')
                modelFl = model_path + '/model_statedict_best.tor'
                torch.save(model, modelFl)
                hist.to_csv(targetpath + '/train_hist.csv', index=False)
            print('Best Testing MIoU: ', best_miou)
    hist.to_csv(targetpath + '/train_hist.csv', index=False)
    writer.close()
    return "Training Finished!"
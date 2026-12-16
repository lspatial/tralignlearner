import datetime
import logging
import os
import sys

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.utils as nn_utils
import torch.optim as optim
from tensorboardX import SummaryWriter
from metric.semetrics import SegMetrics, flatten_metrics, format_iou_summary, format_report

def cov2time(start, end):
    s = int((end - start).total_seconds())
    return f"{s // 3600}:{(s % 3600) // 60}:{s % 60}"

def _setup_logger(snapshot_path):
    os.makedirs(snapshot_path, exist_ok=True)
    log_file = os.path.join(snapshot_path, "log.txt")
    root_logger = logging.getLogger()
    root_logger.setLevel(logging.INFO)

    # Avoid adding duplicate file/stream handlers if trainer() runs multiple times
    has_file = any(
        isinstance(h, logging.FileHandler) and os.path.abspath(h.baseFilename) == os.path.abspath(log_file)
        for h in root_logger.handlers
    )
    if not has_file:
        fh = logging.FileHandler(log_file, mode="a", encoding="utf-8")
        fh.setFormatter(logging.Formatter('[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S'))
        root_logger.addHandler(fh)

    has_stdout = any(
        isinstance(h, logging.StreamHandler) and not isinstance(h, logging.FileHandler)
        for h in root_logger.handlers
    )
    if not has_stdout:
        sh = logging.StreamHandler(sys.stdout)
        sh.setFormatter(logging.Formatter('[%(asctime)s.%(msecs)03d] %(message)s', datefmt='%H:%M:%S'))
        root_logger.addHandler(sh)


def trainer(args, model, optimizer, clip_value=None, clip_norm=None, snapshot_path=None,
            train_dset=None, test_dset=None, targetpath=None, device=None, batch_size=None):
    _setup_logger(snapshot_path)
    logging.info(str(args))

    num_classes = int(args.num_classes)
    binary = (num_classes == 1)
    n_cls = 2 if binary else num_classes

    custom_names = getattr(args, 'target_land', None)
    if custom_names and not binary:
        names = list(custom_names)
    elif binary:
        target_label = getattr(args, 'target_land', None) or getattr(args, 'land_class', None) or 'foreground'
        names = ['background', str(target_label)]
    else:
        names = [f'class_{i}' for i in range(n_cls)]

    print(f"Training with {n_cls} classes: {names}; binary={binary}, target_land={getattr(args, 'target_land', None)}")
    if len(names) != n_cls:
        raise ValueError(f"Expected {n_cls} class names for {n_cls}-class evaluation, got {len(names)}: {names}")

    probs_out = bool(getattr(args, 'output_is_prob', False))
    select_key = 'miou'

    if device is None:
        device = next(model.parameters()).device

    bs = batch_size if batch_size is not None else args.batch_size
    logging.info("Task: %s (%d eval classes: %s)", "binary" if binary else "multiclass", n_cls, names)
    logging.info("The length of train set is: %d", len(train_dset))
    logging.info("The length of test set is: %d", len(test_dset))

    trainloader = torch.utils.data.DataLoader(train_dset, batch_size=bs, shuffle=True, num_workers=0)
    test_loader = torch.utils.data.DataLoader(test_dset, batch_size=bs, shuffle=False, num_workers=0)

    if args.n_gpu > 1:
        model = nn.DataParallel(model)
    model.train()
    def prep_label(label):
        if label.dim() == 4 and label.size(1) == 1:
            label = label.squeeze(1)
        return label.long()
    if binary:
        from metric.lossmetrics import DiceBCELoss
        criterion = DiceBCELoss().to(device)

        def loss_fn(out, label):
            if out.dim() == 4 and out.size(1) == 1:
                out = out.squeeze(1)
            if label.dim() == 4 and label.size(1) == 1:
                label = label.squeeze(1)
            return criterion(out, label.float())
    else:
        from segmentation_models_pytorch.losses import LovaszLoss
        weight = (torch.tensor([0.18, 0.09, 0.18, 0.18, 0.18, 0.18, 0.01]).to(device)
                  if n_cls == 7 else None)
        ce = nn.CrossEntropyLoss(weight=weight).to(device)
        lovasz = LovaszLoss(mode="multiclass").to(device)

        def loss_fn(out, label):
            label = prep_label(label)
            label = label.long()
            return 0.3 * ce(out, label) + 0.6 * lovasz(out, label)

    def to_pred(out):
        if binary:
            if out.dim() == 4 and out.size(1) == 1:
                out = out.squeeze(1)
            prob = out if probs_out else torch.sigmoid(out)
            return (prob >= 0.5).long()
        return out.argmax(dim=1)

    def prep_label(label):
        if label.dim() == 4 and label.size(1) == 1:
            label = label.squeeze(1)
        return label.long()

    @torch.no_grad()
    def evaluate(loader):
        model.eval()
        metrics = SegMetrics(n_cls, device)
        total_loss, n_batches = 0.0, 0
        for batch in loader:
            img, mask = batch[0].to(device), batch[1].to(device)
            out = model(img)
            total_loss += loss_fn(out, mask).item()
            n_batches += 1
            metrics.update(to_pred(out), prep_label(mask))
        model.train()
        res = metrics.compute()
        res['loss'] = total_loss / max(n_batches, 1)
        return res

    writer = SummaryWriter(os.path.join(snapshot_path, 'log'))
    iter_num, show_time, hist = 0, 5, None
    max_epoch = args.max_epochs
    max_iterations = max(max_epoch * len(trainloader), 1)
    model_path = os.path.join(targetpath, 'model')
    os.makedirs(model_path, exist_ok=True)
    logging.info("%d iterations per epoch. %d max iterations", len(trainloader), max_iterations)

    best_score = -np.inf
    if args.lr_scheduler == 'cosine':
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max_iterations,
            eta_min=0.00001,
            last_epoch=-1,
        )
    elif args.lr_scheduler == 'exponential':
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.95)
    elif args.lr_scheduler == 'polynomial':
        scheduler = torch.optim.lr_scheduler.PolynomialLR(optimizer, total_iters=max_iterations, power=0.9)
    elif args.lr_scheduler == 'linear':
        scheduler = torch.optim.lr_scheduler.LinearLR(
            optimizer, start_factor=1.0, end_factor=0.0, total_iters=max_iterations
        )
    else:
        scheduler = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=max_iterations)

    for epoch_num in range(1, max_epoch + 1):
        print('Epoch ', epoch_num, ' ... ...')
        model.train()
        train_metrics = SegMetrics(n_cls, device)
        loss_sum = 0.0

        for batch in trainloader:
            image_batch, label_batch = batch[0].to(device), batch[1].to(device)
            masks_pred = model(image_batch)
            loss = loss_fn(masks_pred, label_batch)
            optimizer.zero_grad()
            loss.backward()
            if clip_value is not None:
                nn_utils.clip_grad_value_(model.parameters(), clip_value)
            if clip_norm is not None:
                nn_utils.clip_grad_norm_(model.parameters(), max_norm=clip_norm)
            optimizer.step()
            if scheduler is not None:
                scheduler.step()
            current_lr = optimizer.param_groups[0]['lr']
            iter_num += 1
            loss_sum += loss.item()
            writer.add_scalar('info/lr', current_lr, iter_num)
            writer.add_scalar('info/total_loss', loss.item(), iter_num)
            if iter_num % 20 == 0:
                logging.info('iteration %d : loss : %f' % (iter_num, loss.item()))

            with torch.no_grad():
                train_metrics.update(to_pred(masks_pred.detach()), prep_label(label_batch))

        res_tr = train_metrics.compute()
        res_tr['loss'] = loss_sum / max(len(trainloader), 1)
        logging.info("Epoch %d | train loss %.4f | acc %.4f | %s | P %.4f | R %.4f | F1 %.4f",
                     epoch_num, res_tr['loss'], res_tr['acc'], format_iou_summary(res_tr, names),
                     res_tr['mprecision'], res_tr['mrecall'], res_tr['mf1'])

        if epoch_num == 1 or epoch_num % show_time == 0 or epoch_num == max_epoch:
            torch.cuda.empty_cache()
            start = datetime.datetime.now()
            res_te = evaluate(test_loader)
            logging.info('Testing took about %s', cov2time(start, datetime.datetime.now()))

            logging.info(format_report(res_tr, names, f"[Epoch {epoch_num}] TRAIN"))
            logging.info(format_report(res_te, names, f"[Epoch {epoch_num}] TEST"))

            for split, res in (('train', res_tr), ('test', res_te)):
                pd.DataFrame(res['cm'], index=[f'true_{n}' for n in names],
                             columns=[f'pred_{n}' for n in names]).to_csv(
                    os.path.join(targetpath, f"confusion_{split}_epoch{epoch_num}.csv"))
                writer.add_scalar(f'{split}/miou', res['miou'], epoch_num)
                writer.add_scalar(f'{split}/f1', res['mf1'], epoch_num)
                for cls_idx, cls_name in enumerate(names):
                    writer.add_scalar(f'{split}/iou_{cls_name}', res['iou'][cls_idx], epoch_num)

            row = {'epoch': epoch_num}
            row.update(flatten_metrics('train', res_tr, names=names))
            row.update(flatten_metrics('test', res_te, names=names))
            ametrics = pd.DataFrame(row, index=[epoch_num])
            hist = ametrics if hist is None else pd.concat([hist, ametrics], ignore_index=True)

            score = res_te[select_key]
            if np.isfinite(score) and score > best_score:
                best_score = score
                net = model.module if isinstance(model, nn.DataParallel) else model
                torch.save(net.state_dict(), os.path.join(model_path, 'model_statedict_best.pth'))
                torch.save(net, os.path.join(model_path, 'model_statedict_best.tor'))
                for split, res in (('train', res_tr), ('test', res_te)):
                    pd.DataFrame(res['cm'], index=names, columns=names).to_csv(
                        os.path.join(targetpath, f"confusion_{split}_best.csv"))
            logging.info('Best test %s: %.4f', select_key, best_score)
            hist.to_csv(os.path.join(targetpath, 'train_hist.csv'), index=False)

    if hist is not None:
        hist.to_csv(os.path.join(targetpath, 'train_hist.csv'), index=False)
    writer.close()
    return "Training Finished!"
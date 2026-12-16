import numpy as np
import pandas as pd
import torch

# --------------------------------------------------------------------------- #
# Metrics: one confusion matrix -> IoU / precision / recall / F1 per class
# --------------------------------------------------------------------------- #
class SegMetrics:
    """Confusion matrix accumulator. Rows = true class, columns = predicted class."""

    def __init__(self, n_classes, device):
        self.n = n_classes
        self.cm = torch.zeros(n_classes, n_classes, dtype=torch.int64, device=device)

    @torch.no_grad()
    def update(self, pred, target):
        pred = pred.reshape(-1).long()
        target = target.reshape(-1).long()
        keep = (target >= 0) & (target < self.n) & (pred >= 0) & (pred < self.n)
        idx = target[keep] * self.n + pred[keep]
        self.cm += torch.bincount(idx, minlength=self.n ** 2).reshape(self.n, self.n)

    def compute(self):
        cm = self.cm.cpu().numpy().astype(np.float64)
        tp = np.diag(cm)
        fp = cm.sum(axis=0) - tp
        fn = cm.sum(axis=1) - tp

        def div(a, b):
            out = np.full_like(a, np.nan)
            np.divide(a, b, out=out, where=b > 0)
            return out

        def nanmean(x):
            return float(np.nanmean(x)) if np.isfinite(x).any() else float('nan')

        iou = div(tp, tp + fp + fn)
        prec = div(tp, tp + fp)
        rec = div(tp, tp + fn)
        f1 = div(2 * tp, 2 * tp + fp + fn)
        total = cm.sum()
        return dict(
            cm=cm.astype(np.int64), iou=iou, precision=prec, recall=rec, f1=f1,
            acc=float(tp.sum() / total) if total > 0 else float('nan'),
            miou=nanmean(iou), mprecision=nanmean(prec), mrecall=nanmean(rec), mf1=nanmean(f1),
        )


def format_iou_summary(res, names):
    """Return a concise one-line summary of IoU for every class (or bg + target in binary)."""
    parts = []
    for i, name in enumerate(names):
        val = res['iou'][i] if i < len(res['iou']) else float('nan')
        val_str = f"{val:.4f}" if np.isfinite(val) else "nan"
        parts.append(f"{name}={val_str}")
    miou_str = f"{res['miou']:.4f}" if np.isfinite(res['miou']) else "nan"
    return f"IoU [{', '.join(parts)}] | mIoU={miou_str}"


def format_report(res, names, title):
    df = pd.DataFrame({'IoU': res['iou'], 'Precision': res['precision'],
                       'Recall': res['recall'], 'F1': res['f1']}, index=names)
    df.loc['mean'] = [res['miou'], res['mprecision'], res['mrecall'], res['mf1']]
    cm_df = pd.DataFrame(res['cm'], index=[f'true_{n}' for n in names],
                         columns=[f'pred_{n}' for n in names])
    return (f"{title} | loss: {res['loss']:.4f} | overall acc: {res['acc']:.4f} | "
            f"{format_iou_summary(res, names)}\n"
            f"{df.round(4).to_string()}\n"
            f"Confusion matrix (rows = true, cols = predicted):\n{cm_df.to_string()}")


def flatten_metrics(prefix, res, names=None):
    row = {f'{prefix}_loss': res['loss'], f'{prefix}_acc': res['acc'],
           f'{prefix}_miou': res['miou'], f'{prefix}_precision': res['mprecision'],
           f'{prefix}_recall': res['mrecall'], f'{prefix}_f1': res['mf1']}
    for i in range(len(res['iou'])):
        row[f'{prefix}_iou_{i}'] = res['iou'][i]
        row[f'{prefix}_precision_{i}'] = res['precision'][i]
        row[f'{prefix}_recall_{i}'] = res['recall'][i]
        row[f'{prefix}_f1_{i}'] = res['f1'][i]
        if names is not None and i < len(names):
            safe_name = str(names[i]).strip().replace(' ', '_')
            row[f'{prefix}_iou_{safe_name}'] = res['iou'][i]
    return row
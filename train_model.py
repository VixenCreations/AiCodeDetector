#!/usr/bin/env python3
"""
train_model.py - Train a PyTorch classifier (ai / tool / human) on the scan logs.

This is the learned counterpart to train.py's hand-tuned verdict: instead of fixed
indicator weights, a small neural net learns the optimal weighting of indicator
features to separate AI-generated code, AI-tool source, and human code.

Data: every file in logs/ becomes a feature vector of per-indicator hit counts
(+ totals), labelled by its target's class in logs/labels.json. Files with no
findings are included as all-zero vectors (the realistic distribution).

Run:
    python train_model.py                 # train on all files, 3 classes
    python train_model.py --flagged-only  # only files with >=1 finding (easier task)
    python train_model.py --epochs 400
Outputs the model to detector/ai_model.pt (weights + feature/class metadata + scaler),
right next to detect.py which consumes it.
"""
import sys
import copy
import itertools
import argparse
import importlib.util
from collections import defaultdict, Counter
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
# The trained model lives with the detector that consumes it (detector/ai_model.pt),
# not in logs/. logs/ holds scan data + labels; detector/ holds the shippable model.
MODEL_PATH = SCRIPT_DIR / 'detector' / 'ai_model.pt'

try:
    import torch
    import torch.nn as nn
except ImportError:
    sys.exit("[model] PyTorch is not installed. Install it with:\n"
             "    python -m pip install torch")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


train = _load('train', SCRIPT_DIR / 'train.py')
analyzer = _load('aca', SCRIPT_DIR / 'Ai-Code-Analyzer.py')
INDICATORS = list(analyzer.INDICATORS.keys())


def build_dataset(flagged_only=False):
    """Return (X, y, feature_names, class_names) tensors built from the scan logs."""
    labels = train.load_labels()
    latest, _, _ = train.collect()
    latest = train.drop_ancestor_targets(latest, labels)

    fidx = {name: i for i, name in enumerate(INDICATORS)}
    nfeat = len(INDICATORS)
    rows, ys = [], []

    for (_mt, target, analyzed, findings, _verdicts) in latest.values():
        cls = train.classify(target, labels)
        per_file = defaultdict(lambda: [0] * nfeat)
        for fd in findings:
            ind = fd.get('indicator', '')
            if ind in fidx:
                per_file[fd.get('file', '')][fidx[ind]] += 1
        for vec in per_file.values():
            rows.append(vec)
            ys.append(cls)
        if not flagged_only:
            for _ in range(max(0, analyzed - len(per_file))):
                rows.append([0] * nfeat)
                ys.append(cls)

    # Augment with two aggregate features.
    feature_names = INDICATORS + ['_total_hits', '_distinct_indicators']
    aug = [v + [sum(v), sum(1 for x in v if x > 0)] for v in rows]

    class_names = sorted(set(ys))
    cidx = {c: i for i, c in enumerate(class_names)}
    X = torch.tensor(aug, dtype=torch.float32)
    y = torch.tensor([cidx[c] for c in ys], dtype=torch.long)
    return X, y, feature_names, class_names


class Net(nn.Module):
    def __init__(self, n_in, n_out, hidden=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_in, hidden), nn.ReLU(), nn.Dropout(0.2),
            nn.Linear(hidden, n_out))

    def forward(self, x):
        return self.net(x)


def metrics(y_true, y_pred, class_names):
    n = len(class_names)
    cm = [[0] * n for _ in range(n)]
    for t, p in zip(y_true.tolist(), y_pred.tolist()):
        cm[t][p] += 1
    acc = sum(cm[i][i] for i in range(n)) / max(1, len(y_true))
    per = {}
    for i, c in enumerate(class_names):
        tp = cm[i][i]
        fp = sum(cm[j][i] for j in range(n)) - tp
        fn = sum(cm[i]) - tp
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per[c] = (prec, rec, f1, sum(cm[i]))
    return acc, per, cm


def main():
    ap = argparse.ArgumentParser(description="Train the PyTorch ai/tool/human classifier.")
    ap.add_argument('--epochs', type=int, default=300)
    ap.add_argument('--flagged-only', action='store_true',
                    help="train only on files with >=1 finding (more learnable)")
    ap.add_argument('--resume', action='store_true',
                    help="warm-start from detector/ai_model.pt and keep training "
                         "(run repeatedly to train iteratively as logs grow)")
    ap.add_argument('--forever', '--keep-going', action='store_true', dest='forever',
                    help="train indefinitely until you press Ctrl+C; ignores --epochs. "
                         "Only the best-validation model is ever saved.")
    ap.add_argument('--eval-every', type=int, default=0,
                    help="evaluate validation (and save if improved) every N epochs; "
                         "0 = auto (epochs/6, min 1)")
    ap.add_argument('--select-by', choices=['acc', 'macro_f1'], default='acc',
                    help="metric used to decide the best model to keep "
                         "(acc = overall accuracy, macro_f1 = mean per-class F1)")
    ap.add_argument('--seed', type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    X, y, feature_names, class_names = build_dataset(args.flagged_only)
    if len(y) == 0 or len(class_names) < 2:
        sys.exit("[model] Need at least two labelled classes with data. "
                 "Check logs/labels.json and that logs/ has scans.")

    print(f"[model] dataset: {len(y)} files, {X.shape[1]} features, classes={class_names}")
    print("[model] class balance: " +
          ", ".join(f"{c}={int((y == i).sum())}" for i, c in enumerate(class_names)))

    # Standardize features.
    mean = X.mean(0, keepdim=True)
    std = X.std(0, keepdim=True).clamp_min(1e-6)

    ckpt_path = MODEL_PATH
    resume_ck = None
    if args.resume and ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        if ck.get('features') == feature_names and ck.get('classes') == class_names:
            resume_ck = ck
            mean, std = ck['mean'], ck['std']  # keep the original scaler valid for the weights
            print(f"[model] resuming from {ckpt_path} (iterative warm-start)")
        else:
            print("[model] checkpoint incompatible (features/classes changed) - fresh start")

    Xn = (X - mean) / std

    # Stratified-ish 80/20 split.
    g = torch.Generator().manual_seed(args.seed)
    perm = torch.randperm(len(y), generator=g)
    cut = int(0.8 * len(y))
    tr, va = perm[:cut], perm[cut:]

    # Inverse-frequency class weights for the imbalance.
    counts = torch.bincount(y[tr], minlength=len(class_names)).float().clamp_min(1)
    weights = counts.sum() / (len(class_names) * counts)

    model = Net(X.shape[1], len(class_names))
    if resume_ck is not None:
        model.load_state_dict(resume_ck['state_dict'])
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=1e-4)
    lossf = nn.CrossEntropyLoss(weight=weights)

    out = MODEL_PATH
    out.parent.mkdir(parents=True, exist_ok=True)

    def eval_val():
        model.eval()
        with torch.no_grad():
            vp = model(Xn[va]).argmax(1)
        return metrics(y[va], vp, class_names)

    def selection_score(acc, per):
        if args.select_by == 'macro_f1':
            return sum(v[2] for v in per.values()) / max(1, len(per))
        return acc

    def save_checkpoint(acc, score):
        torch.save({'state_dict': model.state_dict(), 'features': feature_names,
                    'classes': class_names, 'mean': mean, 'std': std,
                    'flagged_only': args.flagged_only,
                    'val_acc': acc, 'select_by': args.select_by, 'val_score': score}, out)

    # Best-on-validation model selection: disk always holds the most accurate
    # model we've seen, so continued training can never regress what's saved.
    # On resume we re-score the loaded weights on the *current* split, so the
    # bar to beat is honest even as the dataset grows.
    base_acc, base_per, _ = eval_val()
    best_acc = base_acc
    best_score = selection_score(base_acc, base_per)
    best_state = copy.deepcopy(model.state_dict())
    origin = "resumed" if resume_ck is not None else "initial"
    print(f"[model] baseline ({origin}) val_acc {base_acc * 100:.1f}%  "
          f"{args.select_by} {best_score * 100:.1f}% - this is the bar to beat")

    report_every = max(1, args.epochs // 6)
    eval_every = args.eval_every if args.eval_every > 0 else report_every
    epochs = itertools.count() if args.forever else range(args.epochs)
    if args.forever:
        print("[model] training forever - press Ctrl+C to stop "
              "(only saves when validation improves)")

    ep = -1
    try:
        for ep in epochs:
            model.train()
            opt.zero_grad()
            loss = lossf(model(Xn[tr]), y[tr])
            loss.backward()
            opt.step()
            if (ep + 1) % eval_every == 0:
                acc, per, _ = eval_val()
                score = selection_score(acc, per)
                tag = ""
                if score > best_score:
                    best_acc, best_score = acc, score
                    best_state = copy.deepcopy(model.state_dict())
                    save_checkpoint(best_acc, best_score)
                    tag = "  <- new best, saved"
                print(f"  epoch {ep + 1:>5}  loss {loss.item():.3f}  "
                      f"val_acc {acc * 100:.1f}%  best {best_score * 100:.1f}%{tag}")
    except KeyboardInterrupt:
        print(f"\n[model] stopped at epoch {ep + 1}")

    # Restore the best weights so the final report (and the saved file) reflect
    # the best model we found, never the last - possibly worse - epoch.
    model.load_state_dict(best_state)
    save_checkpoint(best_acc, best_score)
    acc, per, cm = eval_val()

    print(f"\n[model] VALIDATION  ({len(va)} held-out files)  overall acc {acc * 100:.1f}%")
    print(f"  {'class':<8}{'precision':>11}{'recall':>9}{'f1':>8}{'support':>9}")
    for c in class_names:
        p, r, f, s = per[c]
        print(f"  {c:<8}{p * 100:>10.1f}%{r * 100:>8.1f}%{f * 100:>7.1f}%{s:>9}")
    print("  confusion (rows=true, cols=pred): " +
          " | ".join(class_names))
    for i, c in enumerate(class_names):
        print(f"    {c:<8} " + "  ".join(f"{v:>6}" for v in cm[i]))

    # Feature importance = abs first-layer weights summed per input feature.
    w = model.net[0].weight.detach().abs().sum(0)
    order = torch.argsort(w, descending=True)
    print("\n[model] Top features the net relies on:")
    for i in order[:10].tolist():
        print(f"    {w[i].item():6.2f}  {feature_names[i]}")

    print(f"\n[model] best {args.select_by} {best_score * 100:.1f}% "
          f"(val_acc {best_acc * 100:.1f}%) saved -> {out}")


if __name__ == '__main__':
    main()

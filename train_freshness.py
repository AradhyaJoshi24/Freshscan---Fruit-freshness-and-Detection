"""Train a fresh/rotten head on top of the pretrained MobileNetV2 (transfer learning).

    python train_freshness.py path\\to\\dataset --limit 300

The pretrained network stays frozen and only turns each photo into 1280 numbers (features).
A small linear layer is then trained on those numbers, which is fast even on a laptop CPU.
Folder names must contain fresh/rotten (for example freshapples, rottenbanana). Saves freshness_head.pt.
"""
import argparse
import random

import numpy as np
import torch
from PIL import Image

import ml_model
from dataset_utils import list_labelled_images

CLASSES = ml_model.CLASSES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--limit", type=int, default=300, help="max images per fruit and freshness group")
    ap.add_argument("--epochs", type=int, default=300)
    a = ap.parse_args()
    items = list_labelled_images(a.root, a.limit)
    if len({f for _, f, _ in items}) < 2:
        raise SystemExit("Need both fresh and rotten folders (names containing 'fresh' and 'rotten').")
    random.Random(0).shuffle(items)
    feats, labels = [], []
    for i, (path, truth, _) in enumerate(items, 1):
        try:
            feats.append(ml_model.extract_features(np.array(Image.open(path).convert("RGB"))))
            labels.append(CLASSES.index(truth))
        except Exception as error:
            print("skipped", path, error)
        if i % 50 == 0:
            print(f"features {i}/{len(items)}")
    x = torch.tensor(np.array(feats), dtype=torch.float32)
    y = torch.tensor(labels)
    cut = int(0.8 * len(y))
    xt, yt, xv, yv = x[:cut], y[:cut], x[cut:], y[cut:]
    head = torch.nn.Linear(x.shape[1], 2)
    opt = torch.optim.Adam(head.parameters(), lr=1e-2, weight_decay=1e-4)
    for _ in range(a.epochs):
        opt.zero_grad()
        torch.nn.functional.cross_entropy(head(xt), yt).backward()
        opt.step()
    with torch.no_grad():
        print(f"train accuracy: {(head(xt).argmax(1) == yt).float().mean() * 100:.1f}%  ({len(yt)} images)")
        if len(yv):
            print(f"validation accuracy (images not used for training): {(head(xv).argmax(1) == yv).float().mean() * 100:.1f}%  ({len(yv)} images)")
    torch.save({"weight": head.weight.detach(), "bias": head.bias.detach()}, ml_model.HEAD_PATH)
    print("saved", ml_model.HEAD_PATH)


if __name__ == "__main__":
    main()

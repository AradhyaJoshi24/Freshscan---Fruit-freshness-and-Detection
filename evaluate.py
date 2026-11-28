"""Measure the accuracy of FreshScan on a labelled dataset (folders named like freshapples, rottenbanana).

    python evaluate.py path\\to\\dataset --limit 100

Freshness: the rule-based label counts as Fresh if it says Fresh, otherwise as Rotten (Ageing -> Rotten).
Images where no fruit is found count as wrong. Fruit name accuracy uses only folders whose name contains a fruit.
Add --ml to also test the trained pretrained-model freshness head (needs PyTorch and train_freshness.py first).
"""
import argparse
import collections
from pathlib import Path

from dataset_utils import list_labelled_images
from fruit import load_image, process


def evaluate(root, limit=None, tolerance=50, sensitivity=50, use_ml=False):
    items = list_labelled_images(root, limit)
    stats = {"total": 0, "fresh_ok": 0, "fruit_total": 0, "fruit_ok": 0, "no_fruit": 0, "unreadable": 0,
             "ml_ok": 0, "ml_total": 0, "confusion": collections.Counter(), "ml_confusion": collections.Counter()}
    if use_ml:
        import ml_model
    for path, truth, fruit in items:
        try:
            rgb = load_image(Path(path).read_bytes())
        except ValueError:
            stats["unreadable"] += 1
            continue
        stats["total"] += 1
        result = process(rgb, tolerance, sensitivity)
        if not result["found"]:
            stats["no_fruit"] += 1
            stats["confusion"][(truth, "No fruit")] += 1
        else:
            pred = "Fresh" if result["label"] == "Fresh" else "Rotten"
            stats["confusion"][(truth, pred)] += 1
            stats["fresh_ok"] += pred == truth
            if fruit:
                stats["fruit_total"] += 1
                stats["fruit_ok"] += result["rule_fruit"] == fruit
        if use_ml:
            guess = ml_model.predict_freshness(rgb)["label"]
            stats["ml_total"] += 1
            stats["ml_ok"] += guess == truth
            stats["ml_confusion"][(truth, guess)] += 1
    return stats


def show(title, confusion):
    print(f"\n{title} (rows = truth, columns = prediction)")
    cols = sorted({c for _, c in confusion})
    print("".ljust(10) + "".join(c.ljust(10) for c in cols))
    for t in sorted({t for t, _ in confusion}):
        print(t.ljust(10) + "".join(str(confusion[(t, c)]).ljust(10) for c in cols))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--limit", type=int, default=100, help="max images per fruit and freshness group")
    ap.add_argument("--tolerance", type=int, default=50)
    ap.add_argument("--sensitivity", type=int, default=50)
    ap.add_argument("--ml", action="store_true")
    a = ap.parse_args()
    s = evaluate(a.root, a.limit, a.tolerance, a.sensitivity, a.ml)
    if not s["total"]:
        print("No labelled images found. Folder names must contain fresh/rotten (e.g. freshapples, rottenbanana).")
        return
    print(f"Images tested: {s['total']}  (unreadable: {s['unreadable']}, no fruit found: {s['no_fruit']})")
    print(f"Rule-based freshness accuracy: {100 * s['fresh_ok'] / s['total']:.1f}%")
    if s["fruit_total"]:
        print(f"Rule-based fruit name accuracy: {100 * s['fruit_ok'] / s['fruit_total']:.1f}% of {s['fruit_total']} images")
    show("Rule-based freshness", s["confusion"])
    if a.ml:
        print(f"\nPretrained-model freshness accuracy: {100 * s['ml_ok'] / max(s['ml_total'], 1):.1f}%")
        show("Pretrained-model freshness", s["ml_confusion"])
        print("Note: images used to train the head give an optimistic result. Test on images that were not used for training.")


if __name__ == "__main__":
    main()

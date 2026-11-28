"""Optional pretrained model for naming the fruit (ImageNet MobileNetV2 via torchvision).

It only names the fruit. Freshness still comes from the image-processing code in fruit.py.
ImageNet has no 'mango' or 'red apple' class, so this model has real gaps. The app can show
the rule-based name and the pretrained name side by side so you can compare them.
"""
from pathlib import Path

from PIL import Image

NAMES = {
    "Granny Smith": "Apple", "banana": "Banana", "orange": "Orange", "lemon": "Lemon",
    "strawberry": "Strawberry", "pineapple": "Pineapple", "pomegranate": "Pomegranate",
    "fig": "Fig", "jackfruit": "Jackfruit", "custard apple": "Custard apple",
}
MIN_CONFIDENCE = 0.15
_cache = {}
CLASSES = ["Fresh", "Rotten"]
HEAD_PATH = Path(__file__).with_name("freshness_head.pt")


def is_available():
    try:
        import torch  # noqa: F401
        import torchvision  # noqa: F401
        return True
    except ImportError:
        return False


def name_from_probs(categories, probs, top_k=5):
    """Add up the probability of every ImageNet class that maps to the same fruit name."""
    totals = {}
    for label, p in zip(categories, probs):
        if label in NAMES:
            totals[NAMES[label]] = totals.get(NAMES[label], 0.0) + float(p)
    top = sorted(((label, float(p)) for label, p in zip(categories, probs)), key=lambda x: -x[1])[:top_k]
    if not totals:
        return {"name": "Not recognised", "confidence": 0.0, "top": top}
    best = max(totals, key=totals.get)
    if totals[best] < MIN_CONFIDENCE:
        return {"name": "Not recognised", "confidence": totals[best], "top": top}
    return {"name": best, "confidence": totals[best], "top": top}


def _load():
    if "model" not in _cache:
        import torch
        from torchvision import models
        weights = models.MobileNet_V2_Weights.DEFAULT  # downloads about 14 MB the first time
        model = models.mobilenet_v2(weights=weights).eval()
        _cache.update(model=model, preprocess=weights.transforms(), categories=weights.meta["categories"], torch=torch)
    return _cache


def predict(rgb):
    c = _load()
    torch = c["torch"]
    batch = c["preprocess"](Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(c["model"](batch)[0], dim=0).numpy()
    return name_from_probs(c["categories"], probs)


def extract_features(rgb):
    """1280 numbers describing the photo, from the frozen pretrained network."""
    c = _load()
    torch = c["torch"]
    batch = c["preprocess"](Image.fromarray(rgb)).unsqueeze(0)
    with torch.no_grad():
        return c["model"].features(batch).mean([2, 3])[0].numpy()


def has_freshness_head():
    return HEAD_PATH.exists()


def predict_freshness(rgb):
    """Fresh or Rotten from the trained head. Run train_freshness.py first to create freshness_head.pt."""
    c = _load()
    torch = c["torch"]
    if "head" not in c:
        c["head"] = torch.load(HEAD_PATH)
    feats = torch.tensor(extract_features(rgb))
    probs = torch.softmax(feats @ c["head"]["weight"].T + c["head"]["bias"], dim=0).numpy()
    best = int(probs.argmax())
    return {"label": CLASSES[best], "confidence": float(probs[best]), "fresh_probability": float(probs[0])}

"""Helpers for datasets whose folder names carry the labels, e.g. freshapples/ and rottenbanana/."""
import random
from pathlib import Path

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".webp"}
FRUITS = ["apple", "banana", "orange", "lemon", "strawberry", "mango"]


def parse_folder(name):
    """Return (freshness, fruit) from a folder name. Either can be None if not recognised."""
    n = name.lower().replace("_", " ").replace("-", " ")
    if any(w in n for w in ("rotten", "rotting", "stale", "spoil", "bad")):
        freshness = "Rotten"
    elif "fresh" in n or "good" in n:
        freshness = "Fresh"
    else:
        freshness = None
    fruit = next((f.capitalize() for f in FRUITS if f in n), None)
    return freshness, fruit


def list_labelled_images(root, limit=None, seed=0):
    """List (path, freshness, fruit) for every image whose parent folder name gives a freshness label.
    limit = maximum images per (freshness, fruit) group, so one big folder does not dominate."""
    groups = {}
    for path in sorted(Path(root).rglob("*")):
        if path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        freshness, fruit = parse_folder(path.parent.name)
        if freshness is None:
            continue
        groups.setdefault((freshness, fruit), []).append(path)
    rng = random.Random(seed)
    items = []
    for (freshness, fruit), paths in groups.items():
        rng.shuffle(paths)
        items += [(p, freshness, fruit) for p in (paths[:limit] if limit else paths)]
    return items

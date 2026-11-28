import io

import cv2
import numpy as np
from PIL import Image, ImageOps

DEFAULTS = {"tolerance": 50, "sensitivity": 50}
GREEN, ORANGE, RED = (40, 170, 60), (240, 150, 20), (220, 40, 40)


def load_image(data, max_side=800):
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except (OSError, ValueError, Image.DecompressionBombError):
        raise ValueError("This file could not be read as an image.")
    if img.format not in ("JPEG", "PNG", "WEBP"):
        raise ValueError("Please upload a JPG, PNG or WEBP image.")
    img = ImageOps.exif_transpose(img).convert("RGBA")
    page = Image.alpha_composite(Image.new("RGBA", img.size, "white"), img)
    rgb = np.array(page.convert("RGB"))
    height, width = rgb.shape[:2]
    if min(height, width) < 32:
        raise ValueError("The image is too small (minimum 32 pixels per side).")
    if max(height, width) > max_side:
        scale = max_side / max(height, width)
        rgb = cv2.resize(rgb, (round(width * scale), round(height * scale)), interpolation=cv2.INTER_AREA)
    return rgb


def segment(rgb, tolerance=50):
    """Separate the fruit from a plain background. Returns (mask 0/255, contour or None)."""
    height, width = rgb.shape[:2]
    lab = cv2.cvtColor(cv2.GaussianBlur(rgb, (0, 0), 2), cv2.COLOR_RGB2LAB).astype(np.float32)
    b = max(height // 20, 2)
    border = np.concatenate([lab[:b].reshape(-1, 3), lab[-b:].reshape(-1, 3),
                             lab[:, :b].reshape(-1, 3), lab[:, -b:].reshape(-1, 3)])
    diff = lab - np.median(border, axis=0)
    diff[..., 0] *= 0.35  # lightness counts less, so grey shadows are not treated as fruit
    distance = np.linalg.norm(diff, axis=2)
    distance = np.clip(distance * 4, 0, 255).astype(np.uint8)
    otsu, _ = cv2.threshold(distance, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    factor = 2 ** ((tolerance - 50) / 25)  # 50 = automatic Otsu; lower keeps more, higher keeps less
    mask = ((distance > min(max(otsu * factor, 8), 250)) * 255).astype(np.uint8)
    k = max(3, min(height, width) // 40) | 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    mask = cv2.morphologyEx(cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel), cv2.MORPH_OPEN, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return np.zeros_like(mask), None
    biggest = max(contours, key=cv2.contourArea)
    if cv2.contourArea(biggest) < 0.02 * height * width:
        return np.zeros_like(mask), None
    clean = np.zeros_like(mask)
    cv2.drawContours(clean, [biggest], -1, 255, cv2.FILLED)
    return clean, biggest


def find_spots(rgb, mask, sensitivity=50):
    """Dark or brown blemishes inside the fruit. Returns (spot mask bool, fruit area used)."""
    height, width = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    k = max(15, min(height, width) // 8) | 1
    local = cv2.medianBlur(gray, k).astype(np.int16)
    darker = local - gray.astype(np.int16) > 55 - sensitivity * 0.5
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    dim = 90 + sensitivity * 1.2  # brightness limit for 'dark' patches; grows with sensitivity (150 at 50)
    brown = (hue >= 5) & (hue <= 25) & (sat > 60) & (val < dim)
    black = val < 20 + sensitivity * 0.6
    # mould: pale/dull patches (much less colourful than the healthy peel) and muddy grey-green patches
    inside = mask > 0
    healthy = np.percentile(sat[inside & (val > 60)], 75) if (inside & (val > 60)).any() else 0
    dull = (sat < (0.25 + sensitivity * 0.005) * healthy) & (val > 100)
    muddy = (hue >= 25) & (hue <= 45) & (sat < 140) & (val < dim)
    e = max(3, min(height, width) // 40) | 1
    inner = cv2.erode(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (e, e))) > 0
    spots = ((darker | brown | black | dull | muddy) & inner).astype(np.uint8)
    spots = cv2.morphologyEx(spots, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return spots > 0, max(int(inner.sum()), 1)


def freshness(rgb, mask, spots, area):
    ratio = float(spots.sum()) / area
    brightness = float(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[..., 2][mask > 0].mean())
    score = 100 - 220 * ratio - max(0, 110 - brightness) * 0.3
    score = float(np.clip(score, 0, 100))
    label = "Fresh" if score >= 70 else "Ageing" if score >= 40 else "Rotten"
    return score, label, ratio


def classify(rgb, mask, contour, spots):
    """Rule-based fruit name from hue share (healthy pixels only) and shape."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    use = (mask > 0) & ~spots & (hsv[..., 1] > 60) & (hsv[..., 2] > 50)
    if use.sum() < 50:
        return "Unknown", "none"
    hue = hsv[..., 0][use]
    shares = {
        "red": np.mean((hue < 8) | (hue > 165)),
        "orange": np.mean((hue >= 8) & (hue < 20)),
        "yellow": np.mean((hue >= 20) & (hue < 35)),
        "green": np.mean((hue >= 35) & (hue < 85)),
    }
    colour = max(shares, key=shares.get)
    if shares[colour] < 0.3:
        return "Unknown", colour
    (_, _), (w, h), _ = cv2.minAreaRect(contour)
    aspect = max(w, h) / max(min(w, h), 1)
    hull = cv2.convexHull(contour)  # hull ignores a stem or small bumps
    circularity = 4 * np.pi * cv2.contourArea(hull) / max(cv2.arcLength(hull, True) ** 2, 1)
    if aspect >= 2.0 and colour in ("yellow", "green"):
        return "Banana", colour
    if colour == "yellow":
        mixed = shares["orange"] + shares["green"] >= 0.1  # a mango has orange/green areas, a lemon is one yellow
        ellipse = np.zeros(mask.shape, np.uint8)
        cv2.ellipse(ellipse, cv2.fitEllipse(contour), 255, -1)
        fit = np.logical_and(ellipse > 0, mask > 0).sum() / max(np.logical_or(ellipse > 0, mask > 0).sum(), 1)
        return ("Mango" if mixed or fit < 0.9 else "Lemon"), colour
    if colour == "orange":
        return "Orange", colour
    if colour == "red":
        return ("Strawberry" if aspect >= 1.3 or circularity < 0.8 else "Apple"), colour
    return "Apple", colour


def process(rgb, tolerance=50, sensitivity=50, name=None, freshness_override=None):
    mask, contour = segment(rgb, tolerance)
    if contour is None:
        return {"found": False, "annotated": rgb.copy(), "mask": mask}
    spots, area = find_spots(rgb, mask, sensitivity)
    score, label, ratio = freshness(rgb, mask, spots, area)
    rule_label, rule_score = label, score
    if freshness_override:  # (label, score) from the trained pretrained-model head
        label, score = freshness_override
    rule_fruit, colour = classify(rgb, mask, contour, spots)
    fruit = name or rule_fruit  # a name from the pretrained model can replace the rule-based one
    colour_rgb = {"Fresh": GREEN, "Ageing": ORANGE, "Rotten": RED}[label]
    out = rgb.copy()
    out[spots] = (0.4 * out[spots] + 0.6 * np.array(RED)).astype(np.uint8)
    cv2.drawContours(out, [contour], -1, colour_rgb, max(2, min(rgb.shape[:2]) // 150))
    x, y, w, h = cv2.boundingRect(contour)
    cv2.rectangle(out, (x, y), (x + w, y + h), colour_rgb, 1)
    scale = max(0.5, min(rgb.shape[:2]) / 600)
    cv2.putText(out, f"{fruit}: {label} ({score:.0f})", (x, max(y - 8, 15)),
                cv2.FONT_HERSHEY_SIMPLEX, scale, colour_rgb, 2, cv2.LINE_AA)
    covered = float((mask > 0).mean())
    warning = ("The fruit mask covers most of the picture, so the background is probably not plain. "
               "The result may be unreliable.") if covered > 0.55 else ""
    return {"found": True, "warning": warning, "fruit": fruit, "rule_fruit": rule_fruit, "rule_label": rule_label, "rule_score": rule_score, "colour": colour, "score": score, "label": label,
            "spot_ratio": ratio, "mask": mask, "annotated": out}

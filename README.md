# FreshScan (Mini) — Fruit Detection and Freshness Checker

A small Streamlit app that finds a fruit in a photo, names it, and rates its freshness using classical OpenCV image processing. No machine learning. Everything runs on your own computer.

## Files

| File | Purpose |
|---|---|
| `fruit.py` | All image processing: loading, segmentation, spot detection, freshness score, fruit detection |
| `app.py` | The web interface: upload or camera, sliders, preview, download |
| `tests/test_fruit.py` | Automated tests using synthetic fruit images |
| `requirements.txt` | streamlit, opencv-python-headless, numpy, Pillow |
| `.streamlit/config.toml` | Colours and the 20 MB upload limit |

The main code is `fruit.py`. `app.py` only calls it.

## Run on Windows (PowerShell, one command at a time)

```powershell
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Tests: `python -m pip install pytest` then `python -m pytest -q`.

## How fruit.py works (explain in this order)

1. **`load_image`** — opens bytes with Pillow, rejects non-JPEG/PNG/WEBP, applies EXIF rotation, places transparency on white, rejects images under 32 px, shrinks large images. Returns an RGB array.
2. **`segment`** — (preprocessing + segmentation) Gaussian blur, convert to Lab colour space, estimate the background colour as the median of the border pixels, compute each pixel's colour distance from it, apply **Otsu thresholding**, clean with **morphological closing and opening**, keep the **largest contour** and fill it. Output: a binary mask of the fruit.
3. **`find_spots`** — finds blemishes inside the (eroded) mask: pixels much darker than their local **median-blurred** neighbourhood, brown pixels, nearly black pixels, and **mould** (pale/dull patches far less colourful than the healthy peel, and muddy grey-green patches). Small noise is removed by morphological opening.
4. **`freshness`** — score = 100 − 220 × spotted-area ratio − a penalty if the fruit is very dark. Score ≥ 70 is Fresh, 40–70 Ageing, below 40 Rotten.
5. **`classify`** — rule-based detection. Computes the share of red, orange, yellow and green hue pixels (HSV, healthy pixels only) and uses shape (aspect ratio from `minAreaRect`, circularity = 4πA/P²) to decide Apple, Banana, Orange, Lemon, Mango or Strawberry.
6. **`process`** — runs the steps above, adds a warning when the mask covers most of the picture (background probably not plain), and draws the contour, bounding box, red spot overlay and label on the image.

## How app.py works

1. Sidebar: background tolerance, spot sensitivity, and Upload or Camera input.
2. `load_image` errors are shown with `st.error` and the app stops safely.
3. Three columns: original, segmentation mask, annotated result; then four metrics (fruit, freshness, score, spotted area).
4. The download button saves the same annotated array that is on screen.

Streamlit re-runs the whole script on every widget change, so the preview updates when you move a slider.

## Viva questions

- **Why HSV and not RGB for colour?** HSV separates colour (hue) from brightness (value), so lighting changes affect hue less.
- **Why Lab for segmentation?** Distances in Lab roughly match perceived colour difference.
- **What is Otsu thresholding?** It picks the threshold that best separates the histogram into two classes by minimising within-class variance.
- **Why morphological opening and closing?** Closing fills small holes; opening removes small noise specks.
- **Why keep only the largest contour?** To ignore stray blobs and shadows.
- **Why erode the mask before finding spots?** Fruit edges are shadowed and would be counted as dark spots.
- **Why compare with a median-blurred copy?** A spot is a local darkening; the median ignores small spots, so the difference isolates them.
- **How do you tell a banana from a lemon?** Both are yellow; the banana is elongated (high aspect ratio).
- **Is this AI?** No, it is classical image processing with hand-written rules.

## Limitations

Needs one fruit on a plain, contrasting background; a white or very pale fruit on a white background will not segment. Strong shadows, coloured lighting and very dark fruit (e.g. a purple plum) reduce accuracy. Natural dark patterns (a strawberry's seeds, a banana's tips) can count as spots. Fruit names are limited to six types (apple, banana, orange, lemon, mango, strawberry). The freshness score is a heuristic, not a food-safety test. Developed and checked on Linux (OpenCV 4.13); also run on Windows with Python 3.11 and OpenCV 5.0.

## Deploying

See `DEPLOY.md` for Streamlit Community Cloud and Docker steps.

## Optional pretrained model

`ml_model.py` can name the fruit with a pretrained ImageNet MobileNetV2 (torchvision). It is optional and off by default.

```powershell
python -m pip install -r requirements-ml.txt
python -m streamlit run app.py
```

Then choose **Pretrained model** or **Compare both** under "Fruit naming" in the sidebar. The model only names the fruit; freshness always comes from the image-processing code. ImageNet has no mango or red-apple class, so the rule-based names and the pretrained names can differ. The first run downloads about 14 MB of weights.

## Using a dataset: measure accuracy and train a pretrained freshness model

Datasets must have folders whose names contain `fresh` or `rotten` (and ideally the fruit), for example `freshapples/`, `rottenapples/`, `freshbanana/`, `rottenbanana/`. A public example is the Kaggle set "Fruits fresh and rotten for classification" (download it yourself and unzip it).

1. **Measure the accuracy of the rule-based system (no PyTorch needed):**
   `python evaluate.py path\to\dataset --limit 100`
2. **Train the pretrained-model freshness head (needs `requirements-ml.txt`):**
   `python train_freshness.py path\to\dataset --limit 300`
   The MobileNetV2 backbone (pretrained on ImageNet) stays frozen. A small Fresh/Rotten layer is trained on its features and saved as `freshness_head.pt`. It prints a validation accuracy on images that were not used for training.
3. **Compare both on the same images:** `python evaluate.py path\to\dataset --ml` (use images that were not used for training, or the result is optimistic).
4. **Use it in the app:** choose **Pretrained model** or **Compare both** under "Freshness method" in the sidebar.

This is transfer learning, so the report's "no machine learning" statement must be updated to a hybrid: classical image processing plus an optional pretrained model fine-tuned on a dataset.

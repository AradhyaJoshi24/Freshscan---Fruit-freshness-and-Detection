import io

import streamlit as st
from PIL import Image

import ml_model
from fruit import DEFAULTS, load_image, process

st.set_page_config(page_title="FreshScan", layout="wide")
st.title("FreshScan - Fruit Detection and Freshness Checker")
st.write("Upload a photo of one fruit on a plain background. Everything is processed on this computer.")

tolerance = st.sidebar.slider("Background tolerance", 1, 100, DEFAULTS["tolerance"],
                            help="Higher = stricter: less of the picture counts as fruit. Lower = more counts as fruit.")
sensitivity = st.sidebar.slider("Spot sensitivity", 1, 100, DEFAULTS["sensitivity"],
                            help="Higher = more spots are detected, so the score drops. Lower = only clear spots count.")
source = st.sidebar.radio("Input", ["Upload", "Camera"])
RULES, MODEL, BOTH = "Rules (image processing)", "Pretrained model", "Compare both"
mode = st.sidebar.radio("Fruit naming", [RULES, MODEL, BOTH], key="naming",
                        help="The pretrained model (MobileNetV2, ImageNet) only names the fruit. Freshness always uses image processing.")

if source == "Upload":
    file = st.file_uploader("Upload a fruit photo", type=["jpg", "jpeg", "png", "webp"])
else:
    file = st.camera_input("Take a photo of the fruit")
if file is None:
    st.info("Provide a JPG, PNG or WEBP image to begin.")
    st.stop()

try:
    original = load_image(file.getvalue())
except ValueError as error:
    st.error(str(error))
    st.stop()

fmode = st.sidebar.radio("Freshness method", [RULES, MODEL, BOTH], key="fresh",
                         help="The pretrained model is MobileNetV2 with a Fresh/Rotten head that you train with train_freshness.py.")
ml = None
fresh_ml = None
if fmode != RULES:
    if not ml_model.is_available():
        st.warning("The freshness model needs PyTorch. Run: python -m pip install -r requirements-ml.txt. Using rules for now.")
    elif not ml_model.has_freshness_head():
        st.warning("No trained freshness model found. Train one first: python train_freshness.py <dataset folder>. Using rules for now.")
    else:
        try:
            fresh_ml = ml_model.predict_freshness(original)
        except Exception as error:
            st.warning(f"The freshness model could not run ({error}). Using rules for now.")
if mode != RULES:
    if not ml_model.is_available():
        st.warning("The pretrained model needs PyTorch. Run: python -m pip install -r requirements-ml.txt. Using rules for now.")
    else:
        try:
            with st.spinner("Loading the pretrained model (the first time it downloads about 14 MB)..."):
                ml = ml_model.predict(original)
        except Exception as error:
            st.warning(f"The pretrained model could not run ({error}). Using rules for now.")
use_ml = mode == MODEL and ml is not None and ml["name"] != "Not recognised"
override = (fresh_ml["label"], fresh_ml["fresh_probability"] * 100) if fmode == MODEL and fresh_ml else None
result = process(original, tolerance, sensitivity, ml["name"] if use_ml else None, override)
left, middle, right = st.columns(3)
left.image(original, caption="Original", width="stretch")
middle.image(result["mask"], caption="Segmented fruit (mask)", width="stretch")
right.image(result["annotated"], caption="Result", width="stretch")

if not result["found"]:
    st.warning("No fruit found. Use a plain background, or lower the background tolerance.")
    st.stop()

if result["warning"]:
    st.warning(result["warning"])
a, b, c, d = st.columns(4)
a.metric("Fruit", result["fruit"])
b.metric("Freshness", result["label"])
c.metric("Score", f"{result['score']:.0f} / 100")
d.metric("Spotted area", f"{result['spot_ratio'] * 100:.1f}%")

if fmode == BOTH and fresh_ml is not None:
    st.info(f"Rule-based freshness: {result['rule_label']} ({result['rule_score']:.0f})  |  Pretrained model: "
            f"{fresh_ml['label']} ({fresh_ml['confidence'] * 100:.0f}% sure)")
if mode == BOTH and ml is not None:
    same = ml["name"] == result["rule_fruit"]
    st.info(f"Rule-based: {result['rule_fruit']}  |  Pretrained model: {ml['name']} ({ml['confidence'] * 100:.0f}%)  |  "
            + ("They agree." if same else "They differ."))
elif mode == MODEL and ml is not None and not use_ml:
    st.info("The pretrained model did not recognise a known fruit, so the rule-based name is shown.")

buffer = io.BytesIO()
Image.fromarray(result["annotated"]).save(buffer, "PNG")
st.download_button("Download result PNG", buffer.getvalue(), "freshscan_result.png", "image/png")

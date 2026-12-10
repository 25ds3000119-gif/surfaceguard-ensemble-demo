from io import BytesIO
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError
import streamlit as st

@st.cache_resource
def load_ensemble():
    from model import Ensemble

    return Ensemble(Path(__file__).with_name("weights.pt"))


st.set_page_config(page_title="SurfaceGuard AI", layout="wide")
st.title("SurfaceGuard AI")
st.write("Upload a surface strip to see which pixels the ensemble flags as defects.")
upload = st.file_uploader("Surface strip", type=["png", "jpg", "jpeg"],
                          help="Use a 25:4 image, such as 800 × 128 or 1600 × 256.")

if upload is not None:
    from model import CLASSES, prepare_image

    try:
        with Image.open(upload) as image:
            rgb = prepare_image(ImageOps.exif_transpose(image))
    except (UnidentifiedImageError, Image.DecompressionBombError, OSError, ValueError) as error:
        st.error(f"Could not use this image. {error}")
        st.stop()

    st.image(rgb, caption="Input strip")
    if st.button("Predict", type="primary"):
        try:
            with st.spinner("Running ResNet-34 and EfficientNet-B3…"):
                overlay, masks = load_ensemble().predict(rgb)
        except FileNotFoundError:
            st.error("The deployment is missing weights.pt.")
            st.stop()
        st.image(overlay, caption="Predicted defect overlay")
        detected = [label for label, mask in zip(CLASSES, masks) if mask.any()]
        st.write("Detected " + ", ".join(detected) if detected else "No defects detected.")
        st.caption("Red · defect_a   |   Green · defect_b   |   Blue · defect_c   |   Orange · defect_d")
        png = BytesIO()
        overlay.save(png, format="PNG")
        st.download_button("Download overlay", png.getvalue(), "surfaceguard-overlay.png", "image/png",
                           on_click="ignore")

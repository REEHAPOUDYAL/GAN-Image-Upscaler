import streamlit as st
import tempfile
import os
import base64
from PIL import Image
from raster import read_image, raster_to_vector
import numpy as np

st.set_page_config(page_title="Raster to Vector Converter", layout="wide")
st.title("Raster to Vector Converter")
st.markdown("Convert your raster images (icons, logos) to vector SVG format.")

uploaded_file = st.file_uploader("Upload an image (PNG, JPG, JPEG)", type=["png", "jpg", "jpeg"])

FIXED_MAX_DIM = 1000
FIXED_BLUR_KSIZE = 1

def pil_to_bw_preview(pil_image, max_dim=FIXED_MAX_DIM):
    img = pil_image.convert("L")
    img = 255 - np.array(img)
    h, w = img.shape
    scale = min(max_dim / max(h, w), 1.0)
    img = Image.fromarray(img).resize((int(w*scale), int(h*scale))) if scale < 1.0 else Image.fromarray(img)
    return img

if uploaded_file:
    pil_image = read_image(uploaded_file)

    st.sidebar.header("Conversion Settings")
    NUM_COLORS = int(st.sidebar.slider(
        "Number of Colors (0 = Black & White)", 0, 20, 0
    ))
    
    st.write(f"Debug: NUM_COLORS={NUM_COLORS}, Image mode={pil_image.mode}")

    if st.button("Convert to SVG"):
        with st.spinner("Converting..."):
            try:
                svg_output_path = tempfile.NamedTemporaryFile(suffix=".svg", delete=False).name
                raster_to_vector(
                    pil_image,
                    svg_output_path,
                    num_colors=NUM_COLORS,
                )

                with open(svg_output_path, "rb") as f:
                    svg_bytes = f.read()
                svg_base64 = base64.b64encode(svg_bytes).decode()

                st.success("Conversion completed successfully!")
                preview_img = pil_to_bw_preview(pil_image, max_dim=1000) if NUM_COLORS <= 0 else pil_image

                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Original Image (Preview)")
                    st.image(preview_img, use_container_width=True)
                with col2:
                    st.subheader("Vectorized SVG")
                    st.markdown(
                        f'''
                        <div style="width:100%; display:flex; justify-content:center; align-items:center; border:1px solid #ccc; background-color:white;">
                            <img src="data:image/svg+xml;base64,{svg_base64}" style="width:100%; height:auto; object-fit:contain;">
                        </div>
                        ''',
                        unsafe_allow_html=True
                    )

                st.download_button(
                    "⬇ Download SVG",
                    svg_bytes,
                    file_name=os.path.splitext(uploaded_file.name)[0] + "_converted.svg",
                    mime="image/svg+xml"
                )

            except Exception as e:
                st.error(f"Error: {e}")
            finally:
                if os.path.exists(svg_output_path):
                    os.remove(svg_output_path)
else:
    st.info("Upload a raster image above to start.")

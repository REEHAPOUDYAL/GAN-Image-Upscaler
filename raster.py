import cv2
import subprocess
import numpy as np
from PIL import Image, ImageFilter
import os
import tempfile
import vtracer

def read_image(image_path):
    with Image.open(image_path) as img:
        img.load()  
        if img.mode == "RGBA":
            bg = Image.new("RGB", img.size, (255, 255, 255))
            bg.paste(img, mask=img.split()[3])
            img = bg
        elif img.mode != "RGB":
            img = img.convert("RGB")
        img = img.copy()
    return img

def preprocess_image(pil_image, num_colors=0, max_dimension=3000, blur_ksize=5, edge_detection=False):
    img = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    h, w = img.shape[:2]
    if max(h, w) > max_dimension:
        scale = max_dimension / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_CUBIC)

    blur_ksize = max(1, blur_ksize if blur_ksize % 2 != 0 else blur_ksize + 1)
    
    if num_colors == 0:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        if blur_ksize > 1:
            gray_blurred = cv2.GaussianBlur(gray, (blur_ksize, blur_ksize), 0)
        else:
            gray_blurred = gray
        _, combined = cv2.threshold(gray_blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        combined = cv2.bitwise_not(combined) 
        return [combined]
    else:
        return []

def mask_to_svg(mask):
    with tempfile.NamedTemporaryFile(suffix=".pbm", delete=False) as tmp:
        temp_input = tmp.name
        cv2.imwrite(temp_input, mask)

    temp_svg = tempfile.NamedTemporaryFile(suffix=".svg", delete=False).name

    result = subprocess.run(
        [
            'potrace', 
            temp_input, 
            '-s',          
            '-o', temp_svg,
            '--turdsize', '0',     
            '--alphamax', '1.0',  
            '--opttolerance', '0.2' 
        ], 
        capture_output=True
    )

    if result.returncode != 0:
        os.remove(temp_input) 
        os.remove(temp_svg)
        raise RuntimeError("Potrace conversion failed:\n" + result.stderr.decode())

    os.remove(temp_input)
    return temp_svg

def color_image_to_svg(pil_image, svg_path):
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2LAB)
    l, a, b = cv2.split(img_cv)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    img_cv = cv2.merge((cl, a, b))
    pil_image = Image.fromarray(cv2.cvtColor(img_cv, cv2.COLOR_LAB2RGB))

    for _ in range(2):
        pil_image = pil_image.filter(ImageFilter.UnsharpMask(radius=1, percent=180, threshold=2))

    scale = 5
    pil_image = pil_image.resize(
        (pil_image.width * scale, pil_image.height * scale),
        Image.LANCZOS
    )
    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        temp_input_path = tmp.name
        pil_image.save(temp_input_path)

    vtracer.convert_image_to_svg_py(
        temp_input_path,
        svg_path,
        colormode='color',
        hierarchical='stacked',
        mode='spline',
        color_precision=4,
        layer_difference=15,      
        corner_threshold=80,      
        length_threshold=4.0,   
        max_iterations=15,       
        splice_threshold=75,    
        path_precision=6,
        filter_speckle=4
    )

    os.remove(temp_input_path)
    return svg_path


def raster_to_vector(pil_image, svg_path, num_colors=0, blur_ksize=1, edge_detection=False):
    if num_colors == 0:
        masks = preprocess_image(
            pil_image,
            num_colors=0,
            max_dimension=3000,
            blur_ksize=blur_ksize,
            edge_detection=edge_detection
        )
        final_svg = mask_to_svg(masks[0])
        os.rename(final_svg, svg_path)
    else:
        final_svg = color_image_to_svg(pil_image, svg_path)

    return svg_path

if __name__ == "__main__":
    img = read_image("color.png") 
    svg_path = raster_to_vector(img, "image.svg", num_colors=3)  
    print("Vector SVG saved at:", svg_path)

import cv2
import subprocess
import numpy as np
from PIL import Image, ImageFilter
import os
import tempfile
import vtracer
import torch
from skimage.measure import shannon_entropy
from basicsr.archs.rrdbnet_arch import RRDBNet
from math import log10
from realesrgan.utils import RealESRGANer 
import torch 
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan.utils import RealESRGANer 

NET_ARCH = RRDBNet(
    num_in_ch=3, 
    num_out_ch=3, 
    num_feat=64, 
    num_block=23, 
    num_grow_ch=32, 
    scale=4
)

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_WEIGHT_PATH = 'RealESRGAN_x4plus.pth' 

SR_MODEL = RealESRGANer(
    scale=4, 
    model_path=MODEL_WEIGHT_PATH, 
    model=NET_ARCH,              
    pre_pad=0,                   
    half=False, 
    device=DEVICE
)

print(f"Real-ESRGAN model loaded on {DEVICE} using weights from {MODEL_WEIGHT_PATH}")

def analyze_image(pil_image):
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    H, W = img_cv.shape[:2]
    is_low_res = min(H, W) < 1000
    
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    entropy = shannon_entropy(gray)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    
    is_noisy = entropy > 7.5
    is_blurry = laplacian_var < 100 

    if is_blurry or is_noisy:
        denoise_strength = 0.5 
        quality_assessment = "SEVERE_DEGRADATION"
    elif is_low_res:
        denoise_strength = 0.3
        quality_assessment = "LOW_RESOLUTION"
    else:
        denoise_strength = 0.0 
        quality_assessment = "HIGH_QUALITY"

    print(f"Analysis: Resolution=({W}x{H}), Quality={quality_assessment}, Denoise={denoise_strength}")
    
    return {
        "resolution": (W, H),
        "is_low_res": is_low_res,
        "is_degraded": is_noisy or is_blurry,
        "denoise_strength": denoise_strength,
        "quality": quality_assessment
    }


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
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_LINEAR)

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
        return[]

def dynamic_upscale_and_denoise_conditional(pil_image, max_dim=6000):
    analysis = analyze_image(pil_image)
    W_in, H_in = pil_image.size

    if analysis['quality'] == "HIGH_QUALITY" and not analysis['is_low_res']:
        print("Bypassing Real-ESRGAN (High Quality Image).")
        return pil_image

    denoise_strength = analysis['denoise_strength']
    print(f"Applying Real-ESRGAN. Target Denoise Strength: {denoise_strength}")

    img_np = np.array(pil_image)

    with torch.no_grad():
        cleaned_4x_img, _ = SR_MODEL.enhance(img_np, outscale=4)

    cleaned_4x_img = Image.fromarray(cleaned_4x_img)


    W_out, H_out = cleaned_4x_img.size
    if max(W_out, H_out) > max_dim:
        print(f"Supersampled image is too large ({W_out}x{H_out}). Downscaling to max {max_dim} (LANCZOS).")
        scale_factor = max_dim / max(W_out, H_out)

        final_img = cleaned_4x_img.resize(
            (int(W_out * scale_factor), int(H_out * scale_factor)),
            Image.LANCZOS
        )
        return final_img

    else:
        print(f"Upscaling complete: {W_out}x{H_out}.")
        return cleaned_4x_img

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
            '--opttolerance', '0.05'
        ],
        capture_output=True
    )

    if result.returncode != 0:
        os.remove(temp_input)
        os.remove(temp_svg)
        raise RuntimeError("Potrace conversion failed in the image:\n" + result.stderr.decode())

    os.remove(temp_input)
    return temp_svg

def color_image_to_svg(pil_image, svg_path):
    pil_image = dynamic_upscale_and_denoise_conditional(pil_image, max_dim=6000)

    with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
        temp_input_path = tmp.name
        pil_image.save(temp_input_path)

    print("Running vtracer with high-fidelity shape settings...")
    vtracer.convert_image_to_svg_py(
        temp_input_path,
        svg_path,
        colormode='color',
        hierarchical='stacked',
        mode='polygon',
        color_precision=8,     
        layer_difference=6,      
        corner_threshold=1,      
        length_threshold=0.01, 
        max_iterations=20,        
        splice_threshold=45,     
        path_precision=10,       
        filter_speckle=0       
    )   

    os.remove(temp_input_path)
    return svg_path

def raster_to_vector(pil_image, svg_path, num_colors=0, blur_ksize=1, edge_detection=False):
    max_dim_target = 3000 if num_colors == 0 else 6000
    pil_image_enhanced = dynamic_upscale_and_denoise_conditional(pil_image, max_dim=max_dim_target)

    if num_colors == 0:
        masks = preprocess_image(
            pil_image_enhanced,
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
    try:
        img = read_image("color.png") 
        svg_path = raster_to_vector(img, "image_color.svg", num_colors=3)  
        print("Color Vector SVG saved at:", svg_path)
    except RuntimeError as e:
        print(f"An error occurred during color vectorization: {e}")

    try:
        img_bw = read_image("horse.png") 
        svg_path_bw = raster_to_vector(img_bw, "image_bw.svg", num_colors=0, blur_ksize=1)  
        print("B&W Vector SVG saved at:", svg_path_bw)
    except RuntimeError as e:
        print(f"An error occurred during B&W vectorization: {e}")
        
    except ImportError:
        print("Error: RealESRGAN or a required library (like torch) not found. Check installation steps.")
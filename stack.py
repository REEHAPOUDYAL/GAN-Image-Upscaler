import os
import time
from glob import glob
import traceback
import re
import cv2
import numpy as np
from PIL import Image, ImageFilter, ImageDraw, ImageFont, ImageEnhance
import torch
from skimage.measure import shannon_entropy
from basicsr.archs.rrdbnet_arch import RRDBNet
from realesrgan.utils import RealESRGANer

NET_ARCH = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
MODEL_WEIGHT_PATH = 'RealESRGAN_x4plus.pth'

SR_MODEL = RealESRGANer(scale=4, model_path=MODEL_WEIGHT_PATH, model=NET_ARCH, pre_pad=10, tile=256, tile_pad=10, half=False, device=DEVICE)

MAX_PRE_SR_LONG_EDGE = 1500
MIN_TILE = 64
MAX_TILE = 512
DEFAULT_TILE = 256
DEFAULT_TILE_PAD = 10
MAX_DENOISE_STRENGTH = 0.0
MIN_DENOISE_STRENGTH = 0.0

def trim_transparent_padding(pil_image, padding=5):
    if pil_image.mode != "RGBA":
        return pil_image
    alpha = pil_image.getchannel('A')
    bbox = alpha.getbbox()
    if not bbox:
        return pil_image
    W, H = pil_image.size
    left = max(0, bbox[0] - padding)
    upper = max(0, bbox[1] - padding)
    right = min(W, bbox[2] + padding)
    lower = min(H, bbox[3] + padding)
    return pil_image.crop((left, upper, right, lower))

def read_image(image_path):
    with Image.open(image_path) as img:
        img.load()
        original_mode = img.mode
        has_alpha = original_mode in ["RGBA", "LA"]
        alpha_channel = None
        if has_alpha:
            img = trim_transparent_padding(img, padding=5)
            alpha_channel = img.split()[-1]
            img = img.convert("RGB")
        elif img.mode != "RGB":
            img = img.convert("RGB")
        setattr(img, "has_alpha", has_alpha)
        setattr(img, "alpha_channel", alpha_channel)
        setattr(img, "original_size_before_trim", img.size)
        return img.copy()

def analyze_image(pil_image):
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    H, W = img_cv.shape[:2]
    is_low_res = min(H, W) < 1000
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    entropy = shannon_entropy(gray)
    laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
    is_noisy = entropy > 3.0
    is_blurry = laplacian_var < 100
    if is_blurry or is_noisy:
        quality_assessment = "SEVERE_DEGRADATION"
    elif is_low_res:
        quality_assessment = "LOW_RESOLUTION"
    else:
        quality_assessment = "HIGH_QUALITY"
    return {"resolution": (W, H), "is_low_res": is_low_res, "is_noisy": is_noisy, "is_blurry": is_blurry, "denoise_strength": 0.0, "quality": quality_assessment}

def visualize_blur_detection(pil_image):
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    lap = cv2.Laplacian(gray, cv2.CV_64F)
    lap_norm = np.zeros(gray.shape, dtype=np.uint8)
    cv2.normalize(src=np.abs(lap), dst=lap_norm, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    heatmap = cv2.applyColorMap(lap_norm, cv2.COLORMAP_JET)
    blended = cv2.addWeighted(img_cv, 0.6, heatmap, 0.4, 0)
    return Image.fromarray(cv2.cvtColor(blended, cv2.COLOR_BGR2RGB))

def visualize_noise_detection(pil_image):
    img_cv = cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(img_cv, cv2.COLOR_BGR2GRAY)
    gray_norm = np.zeros(gray.shape, dtype=np.uint8)
    cv2.normalize(src=gray, dst=gray_norm, alpha=0, beta=255, norm_type=cv2.NORM_MINMAX)
    colored = cv2.applyColorMap(gray_norm, cv2.COLORMAP_HOT)
    return Image.fromarray(cv2.cvtColor(colored, cv2.COLOR_BGR2RGB))

def preprocess_for_sr(pil_image, max_long_edge=MAX_PRE_SR_LONG_EDGE):
    W, H = pil_image.size
    long_edge = max(W, H)
    if long_edge > max_long_edge:
        scale = max_long_edge / long_edge
        return pil_image.resize((int(W*scale), int(H*scale)), Image.Resampling.LANCZOS), scale
    return pil_image, 1.0

def postprocess_image(pil_img, analysis):
    if analysis["is_blurry"] or analysis["quality"] != "HIGH_QUALITY":
        sharpness_factor = 1.2 if analysis["is_blurry"] else 1.1
        pil_img = ImageEnhance.Sharpness(pil_img).enhance(sharpness_factor)
    pil_img = pil_img.filter(ImageFilter.UnsharpMask(radius=1, percent=120, threshold=3))
    return pil_img

def adaptive_tile_for_resolution(resolution):
    W, H = resolution
    long_edge = max(W, H)
    if long_edge > 3000: tile = min(MAX_TILE, DEFAULT_TILE*2)
    elif long_edge > 1800: tile = DEFAULT_TILE
    elif long_edge > 1000: tile = max(DEFAULT_TILE//2, MIN_TILE)
    else: tile = max(MIN_TILE, DEFAULT_TILE//4)
    tile_pad = max(5, int(tile*0.04))
    return int(tile), int(tile_pad)

def pad_to_multiple(pil_image, multiple=4):
    W, H = pil_image.size
    pad_W = (multiple - (W % multiple)) % multiple
    pad_H = (multiple - (H % multiple)) % multiple
    if pad_W == 0 and pad_H == 0: return pil_image, 0, 0
    new_W, new_H = W+pad_W, H+pad_H
    bg_color = getattr(pil_image, 'detected_bg_color', (255,255,255))
    padded_img = Image.new(pil_image.mode, (new_W,new_H), color=bg_color)
    padded_img.paste(pil_image, (0,0))
    return padded_img, pad_W, pad_H

def upscale_and_denoise(pil_image):
    analysis = analyze_image(pil_image)
    has_alpha = getattr(pil_image, "has_alpha", False)
    alpha_channel = getattr(pil_image, "alpha_channel", None)
    if analysis["quality"] == "HIGH_QUALITY" and not analysis["is_low_res"]:
        final_img = pil_image.copy()
    else:
        pre_img, pre_scale = preprocess_for_sr(pil_image)
        padded_img, pad_W, pad_H = pad_to_multiple(pre_img, multiple=SR_MODEL.scale)
        pre_img = padded_img
        img_cv = cv2.cvtColor(np.array(pre_img), cv2.COLOR_RGB2BGR)
        img_for_sr = cv2.cvtColor(img_cv, cv2.COLOR_BGR2RGB)
        tile, tile_pad = adaptive_tile_for_resolution(pre_img.size)
        SR_MODEL.tile = tile
        SR_MODEL.tile_pad = tile_pad
        sr_img_np = None
        tried = 0
        while tried < 3:
            try:
                with torch.no_grad():
                    sr_img_np, _ = SR_MODEL.enhance(img_for_sr, outscale=4)
                break
            except RuntimeError as e:
                if 'out of memory' in str(e).lower():
                    if torch.cuda.is_available(): torch.cuda.empty_cache()
                    W,H = img_for_sr.shape[1], img_for_sr.shape[0]
                    img_for_sr = cv2.resize(img_for_sr, (max(256,int(W*0.75)), max(256,int(H*0.75))), interpolation=cv2.INTER_AREA)
                    tile = max(MIN_TILE,int(tile*0.5))
                    tile_pad = max(5,int(tile_pad*0.5))
                    SR_MODEL.tile = tile
                    SR_MODEL.tile_pad = tile_pad
                    tried += 1
                    continue
                else: raise
        if sr_img_np is None: raise RuntimeError("Real-ESRGAN failed after retries")
        final_img = Image.fromarray(sr_img_np)
        if pad_W>0 or pad_H>0:
            final_img = final_img.crop((0,0,final_img.width-pad_W*SR_MODEL.scale, final_img.height-pad_H*SR_MODEL.scale))
        final_img = postprocess_image(final_img, analysis)
    return final_img, analysis

def enforce_alpha_transparency(pil_img, original_alpha=None):
    if original_alpha is not None:
        scaled_alpha = original_alpha.resize(pil_img.size, Image.Resampling.LANCZOS)
        pil_img.putalpha(scaled_alpha)
        pil_img = pil_img.convert("RGBA")
    return pil_img

def process_image_pipeline(image_path):
    original_img = read_image(image_path)
    blur_viz = visualize_blur_detection(original_img)
    noise_viz = visualize_noise_detection(original_img)
    upscaled_img, analysis = upscale_and_denoise(original_img)
    upscaled_img_transparent = enforce_alpha_transparency(upscaled_img.copy(), getattr(original_img, "alpha_channel", None))
    return {"original": original_img, "blur_visual": blur_viz, "noise_visual": noise_viz, "upscaled": upscaled_img_transparent, "analysis": analysis}

def create_header(text, width, height, font_size=30):
    try: font = ImageFont.truetype("arial.ttf", font_size)
    except: font = ImageFont.load_default()
    img = Image.new('RGB', (width,height), color='#1e1e1e')
    d = ImageDraw.Draw(img)
    bbox = d.textbbox((0,0), text, font=font)
    d.text(((width-(bbox[2]-bbox[0])/2),(height-(bbox[3]-bbox[1])/2)), text, fill=(255,255,255), font=font)
    return img

def save_enhanced_image_with_alpha(pil_img, output_path):
    if pil_img.mode not in ["RGBA","RGB"]: pil_img = pil_img.convert("RGBA")
    pil_img.save(output_path)

def stack_and_save_images(stages, output_path, spacing=20):
    original_img = stages["original"]
    blur_viz = stages["blur_visual"]
    noise_viz = stages["noise_visual"]
    upscaled_img = stages["upscaled"]

    W_full, H_full = upscaled_img.size

    original_resized = original_img.resize((W_full,H_full), Image.Resampling.LANCZOS)
    blur_resized = blur_viz.resize((W_full,H_full), Image.Resampling.LANCZOS)
    noise_resized = noise_viz.resize((W_full,H_full), Image.Resampling.LANCZOS)

    images_to_stack = [original_resized, blur_resized, noise_resized, upscaled_img]

    header_height = 80
    headers_text = ["Original (4x Matched)", "Blur Map (4x Matched)", "Noise Map (4x Matched)", "Upscaled Result (4x)"]
    header_images = [create_header(text, W_full, header_height).convert("RGBA") for text in headers_text]

    total_width = W_full*4 + spacing*3
    total_height = header_height + H_full

    final_stack = Image.new("RGBA", (total_width, total_height), (0,0,0,0))  

    current_x = 0
    for header in header_images:
        final_stack.paste(header, (current_x,0), header)
        current_x += W_full + spacing

    current_x = 0
    for img in images_to_stack:
        if img.mode != "RGBA": img = img.convert("RGBA")
        final_stack.paste(img, (current_x, header_height), img)
        current_x += W_full + spacing

    final_stack.save(output_path)


if __name__ == "__main__":
    TEST_FOLDER = "rasterss"

    def natural_sort_key(s):
        filename = os.path.basename(s)
        return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]

    if not os.path.exists(TEST_FOLDER):
        print(f"Error: The '{TEST_FOLDER}' folder was not found. Please create it and add images.")
    else:
        image_extensions = ['jpg','jpeg','png']
        all_paths = []

        for ext in image_extensions:
            all_paths.extend(glob(os.path.join(TEST_FOLDER, f'*.{ext}')))
            all_paths.extend(glob(os.path.join(TEST_FOLDER, f'*.{ext.upper()}')))

        output_suffixes = ['_stacked_comparison.png', '_enhanced_4x.png', '_enhanced_4x.jpg']
        image_paths = [p for p in all_paths if not any(p.lower().endswith(suffix) for suffix in output_suffixes)]
        image_paths.sort(key=natural_sort_key)

        if not image_paths:
            print(f"No original images found in '{TEST_FOLDER}'.")
        else:
            print(f"Found {len(image_paths)} image(s) to process in '{TEST_FOLDER}'.")

            for path in image_paths:
                print(f"\n Processing: {os.path.basename(path)} ---")
                start_time = time.time()
                try:
                    stages = process_image_pipeline(path)
                    base_name, ext = os.path.splitext(os.path.basename(path))
                    stacked_path = os.path.join(TEST_FOLDER, f"{base_name}_stacked_comparison.png")
                    stack_and_save_images(stages, stacked_path)
                    upscaled_path = os.path.join(TEST_FOLDER, f"{base_name}_enhanced_4x.png")
                    save_enhanced_image_with_alpha(stages["upscaled"], upscaled_path)

                    elapsed = time.time() - start_time
                    print(f"Done in {elapsed:.1f}s")
                except Exception as e:
                    print(f"Error processing {os.path.basename(path)}: {repr(e)}")
                    traceback.print_exc()


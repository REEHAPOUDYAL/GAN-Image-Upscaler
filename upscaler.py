import os
import time
import re
import traceback
import subprocess
import numpy as np
from glob import glob
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter 

MODEL_NAME = "realesrgan-x4plus" 
REAL_ESRGAN_EXE = "./realesrgan-ncnn-vulkan"
TEST_FOLDER = "testt"

def run_upscayl_cli(input_path, output_path):
    subprocess.run([
        REAL_ESRGAN_EXE,
        "-i", input_path,
        "-o", output_path,
        "-n", MODEL_NAME, 
        "-s", "4",  
        "-f", "png" 
    ], check=True)

def read_image(image_path):
    with Image.open(image_path) as img:
        img.load()
        
        has_alpha = img.mode in ["RGBA", "LA"]
        alpha_channel = None
        
        if has_alpha:
            alpha_channel = img.split()[-1].copy()
            img_body = img.convert("RGB")
        else:
            img_body = img.convert("RGB")
            
        return img_body, alpha_channel 

def enforce_alpha_transparency(pil_img, alpha=None):
    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")
        
    if alpha is not None:
        W, H = pil_img.size
        scaled_alpha = alpha.resize((W, H), Image.Resampling.LANCZOS)
        
        r, g, b, _ = pil_img.split()
        pil_img = Image.merge("RGBA", (r, g, b, scaled_alpha))
        
    return pil_img

def transfer_color_from_source(target_img, source_img):
    W, H = target_img.size
    src_resized = source_img.resize((W, H), Image.Resampling.LANCZOS)
    return Image.fromarray(np.clip(np.array(src_resized), 0, 255).astype(np.uint8))

def upscale_with_upscayl(image_path, alpha):
    base_name, ext = os.path.splitext(os.path.basename(image_path))
    temp_input_path = os.path.join(TEST_FOLDER, f"{base_name}_temp_input.png")
    temp_img_body = Image.open(image_path).convert("RGB")
    temp_img_body.save(temp_input_path)

    tmp_out = os.path.join(TEST_FOLDER, f"{base_name}_tmp_upscaled.png")
    run_upscayl_cli(temp_input_path, tmp_out)
    upscaled_img = Image.open(tmp_out).convert("RGB")
    upscaled_img_with_alpha = enforce_alpha_transparency(upscaled_img, alpha)
    os.remove(tmp_out)
    os.remove(temp_input_path)
    
    return upscaled_img_with_alpha 

def create_header(text, width, height=80, font_size=28):
    try:
        font = ImageFont.truetype("arial.ttf", font_size)
    except:
        font = ImageFont.load_default()
    img = Image.new("RGB", (width, height), color="#1e1e1e")
    draw = ImageDraw.Draw(img)
    draw.text((width / 2, height / 2), text, fill="white", font=font, anchor="mm")
    return img

def create_checkerboard(W, H, size=40):
    color1 = (204, 204, 204, 255)
    color2 = (153, 153, 153, 255)
    tile = Image.new("RGBA", (size * 2, size * 2))
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, size, size], fill=color1)
    draw.rectangle([size, size, size * 2, size * 2], fill=color1)
    draw.rectangle([size, 0, size * 2, size], fill=color2)
    draw.rectangle([0, size, size, size * 2], fill=color2)
    checker = Image.new("RGBA", (W, H))
    for x in range(0, W, tile.width):
        for y in range(0, H, tile.height):
            checker.paste(tile, (x, y))
    return checker

def stack_and_save(original, upscaled, alpha, output_path):
    W, H = upscaled.size
    orig_resized = original.resize((W, H), Image.Resampling.LANCZOS)
    orig_resized_with_alpha = enforce_alpha_transparency(orig_resized, alpha)
    upscaled_with_alpha = upscaled 

    spacing = 20
    total_W = W * 2 + spacing
    header_H = 80
    total_H = H + header_H

    final_img = Image.new("RGBA", (total_W, total_H), (0, 0, 0, 0))
    checker = create_checkerboard(total_W, H)
    final_img.paste(checker, (0, header_H))

    headers = [
        create_header("Original (Resized)", W, header_H),
        create_header("Upscaled Result (4x, " + MODEL_NAME + ")", W, header_H)
    ]

    x = 0
    for h_img in headers:
        final_img.paste(h_img, (x, 0))
        x += W + spacing

    x = 0
    for img in [orig_resized_with_alpha, upscaled_with_alpha]:
        final_img.paste(img, (x, header_H), img) 
        x += W + spacing

    final_img.save(output_path)

def process_all_images():
    if not os.path.exists(TEST_FOLDER):
        print(f"Folder '{TEST_FOLDER}' not found.")
        return

    exts = ("jpg", "jpeg", "png")
    all_imgs = []
    for ext in exts:
        all_imgs.extend([
            p for p in glob(os.path.join(TEST_FOLDER, f"*.{ext}")) 
            if "_temp_input" not in os.path.basename(p) and "_tmp_upscaled" not in os.path.basename(p) and "_enhanced_4x" not in os.path.basename(p)
        ])
        all_imgs.extend([
            p for p in glob(os.path.join(TEST_FOLDER, f"*.{ext.upper()}"))
            if "_temp_input" not in os.path.basename(p) and "_tmp_upscaled" not in os.path.basename(p) and "_enhanced_4x" not in os.path.basename(p)
        ])

    if not all_imgs:
        print("No images found in testt/")
        return

    print(f"Found {len(all_imgs)} image(s). Starting upscale using {MODEL_NAME}…")

    for path in sorted(all_imgs):
        name = os.path.basename(path)
        print(f"\nProcessing {name}")
        start = time.time()
        try:
            img, alpha = read_image(path) 
            upscaled = upscale_with_upscayl(path, alpha)

            out_base, _ = os.path.splitext(path)
            out_upscaled = f"{out_base}_enhanced_4x.png"
            out_stack = f"{out_base}_stacked_comparison.png"
            upscaled.save(out_upscaled)
            stack_and_save(img, upscaled, alpha, out_stack)

            print(f"Done in {time.time() - start:.1f}s")
        except Exception as e:
            print(f"Error on {name}: {e}")
            traceback.print_exc()

if __name__ == "__main__":
    process_all_images()
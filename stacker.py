import os
import time
from glob import glob
import traceback
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import torch

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    HAS_BASR_MODEL = True
except ImportError:
    HAS_BASR_MODEL = False
    class RRDBNet:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, x):
            raise NotImplementedError("RRDBNet is not available.")
    
MODEL_WEIGHT_PATH = 'upscayl-general-x4v3.pth'
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

MAX_PRE_SR_LONG_EDGE = 1500
MIN_TILE = 64
MAX_TILE = 512
DEFAULT_TILE = 256
DEFAULT_TILE_PAD = 10

class UpscaylWrapper:
    def __init__(self, model, scale=4):
        self.model = model
        self.scale = scale
        self.tile = DEFAULT_TILE
        self.tile_pad = max(10, int(self.tile * 0.10)) 

    def enhance(self, img_np, outscale=None):
        H, W = img_np.shape[:2]
        outscale = self.scale if outscale is None else outscale
        tile = self.tile
        pad = self.tile_pad
        stride = tile - pad * 2 
        
        out_H = H * outscale
        out_W = W * outscale
        full_sr = np.zeros((out_H, out_W, 3), dtype=np.uint8)

        y_coords = np.arange(0, H, stride)
        x_coords = np.arange(0, W, stride)
        
        if (y_coords[-1] + tile) < H: y_coords = np.append(y_coords, H - tile)
        if (x_coords[-1] + tile) < W: x_coords = np.append(x_coords, W - tile)
        
        y_coords = np.unique(y_coords)
        x_coords = np.unique(x_coords)
        
        total_tiles = len(y_coords) * len(x_coords)
        
        for y in y_coords:
            for x in x_coords:
                y1 = y
                y2 = y + tile
                x1 = x
                x2 = x + tile

                y2 = min(y2, H)
                x2 = min(x2, W)
                y1 = max(0, y2 - tile)
                x1 = max(0, x2 - tile)
                
                tile_img = img_np[y1:y2, x1:x2].copy()
                
                if tile_img.shape[0] < MIN_TILE or tile_img.shape[1] < MIN_TILE:
                    continue

                img_tensor = torch.from_numpy(tile_img).float().permute(2,0,1).unsqueeze(0)/255.
                img_tensor = img_tensor.to(DEVICE)
                
                with torch.no_grad():
                    out_tile = self.model(img_tensor).clamp(0,1)
                    
                out_tile = (out_tile.squeeze(0).permute(1,2,0).cpu().numpy()*255).astype(np.uint8)
                
                out_tile_H, out_tile_W = out_tile.shape[:2]
                
                out_y1 = y1 * outscale
                out_x1 = x1 * outscale
                out_y2 = y1 * outscale + out_tile_H
                out_x2 = x1 * outscale + out_tile_W

                paste_y1 = out_y1 if y == y_coords[0] else out_y1 + pad * outscale 
                paste_x1 = out_x1 if x == x_coords[0] else out_x1 + pad * outscale
                
                paste_y2 = out_y2 if y == y_coords[-1] else out_y2 - pad * outscale
                paste_x2 = out_x2 if x == x_coords[-1] else out_x2 - pad * outscale
                
                slice_y1 = pad * outscale if y != y_coords[0] else 0
                slice_x1 = pad * outscale if x != x_coords[0] else 0
                slice_y2 = out_tile_H - (pad * outscale if y != y_coords[-1] else 0)
                slice_x2 = out_tile_W - (pad * outscale if x != x_coords[-1] else 0)

                target_H = paste_y2 - paste_y1
                target_W = paste_x2 - paste_x1
                
                source_slice = out_tile[slice_y1:min(slice_y1 + target_H, out_tile_H), 
                                        slice_x1:min(slice_x1 + target_W, out_tile_W)]
                
                if target_H > 0 and target_W > 0 and source_slice.shape[0] == target_H and source_slice.shape[1] == target_W:
                    full_sr[paste_y1:paste_y1 + target_H, paste_x1:paste_x1 + target_W] = source_slice
        
        return full_sr, None

if HAS_BASR_MODEL:
    try:
        ckpt = torch.load(MODEL_WEIGHT_PATH, map_location=DEVICE)
        state_dict = ckpt.get('params_ema') or ckpt.get('params') or ckpt
        
        NET_ARCH = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=64, num_grow_ch=32, scale=4)
        
        new_state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
        NET_ARCH.load_state_dict(new_state_dict, strict=False)
        NET_ARCH.eval().to(DEVICE)
        
        SR_MODEL = UpscaylWrapper(NET_ARCH)
        print(f"Loaded Super Resolution model on {DEVICE}.") 

    except Exception as e:
        print(f"FAILED TO LOAD SR MODEL: {type(e).__name__}. Falling back to Lanczos.")
        class DummyUpscaylWrapper:
            def __init__(self, scale=4): self.scale = scale
            def enhance(self, img_np, outscale=None):
                import cv2
                return cv2.resize(img_np, (img_np.shape[1]*self.scale, img_np.shape[0]*self.scale), interpolation=cv2.INTER_LANCZOS4), None
        SR_MODEL = DummyUpscaylWrapper(scale=4)
else:
    class DummyUpscaylWrapper:
        def __init__(self, scale=4): self.scale = scale
        def enhance(self, img_np, outscale=None):
            import cv2 
            return cv2.resize(img_np, (img_np.shape[1]*self.scale, img_np.shape[0]*self.scale), interpolation=cv2.INTER_LANCZOS4), None
    SR_MODEL = DummyUpscaylWrapper(scale=4)


def read_image(image_path):
    with Image.open(image_path) as img:
        img.load()
        original_mode = img.mode
        has_alpha = original_mode in ["RGBA", "LA"]
        alpha_channel = None
        
        if has_alpha:
            alpha_channel = img.split()[-1]
            img = img.convert("RGB") 
        elif img.mode != "RGB":
            img = img.convert("RGB")

        class ImageContainer(Image.Image):
            def __init__(self, pil_image, alpha_channel_mask):
                super().__init__()
                self.img_body = pil_image 
                self.alpha_channel_mask = alpha_channel_mask 
                self.original_size_before_trim = pil_image.size

            @property
            def size(self): return self.img_body.size
            @property
            def mode(self): return self.img_body.mode
            def convert(self, mode): return self.img_body.convert(mode)
            def split(self): return self.img_body.split()
            def copy(self): return self.img_body.copy()
            def getpixel(self, xy): return self.img_body.getpixel(xy) 

        return img.copy(), alpha_channel.copy() if alpha_channel else None

def analyze_image(pil_image):
    W, H = pil_image.size
    is_low_res = min(H, W) < 1000
    quality_assessment = "LOW_RESOLUTION" if is_low_res else "HIGH_QUALITY"
    return {"resolution": (W, H), "is_low_res": is_low_res, "quality": quality_assessment}


def enforce_alpha_transparency(pil_img, original_alpha=None):
    if pil_img.mode != "RGBA":
        pil_img = pil_img.convert("RGBA")
        
    if original_alpha is not None:
        W, H = pil_img.size
        scaled_alpha = original_alpha.resize((W, H), Image.Resampling.LANCZOS)
        
        r, g, b, _ = pil_img.split()
        pil_img = Image.merge("RGBA", (r, g, b, scaled_alpha))
    
    return pil_img

def preprocess_for_sr(pil_image, max_long_edge=MAX_PRE_SR_LONG_EDGE):
    W, H = pil_image.size
    long_edge = max(W, H)
    if long_edge > max_long_edge:
        scale = max_long_edge / long_edge
        return pil_image.resize((int(W*scale), int(H*scale)), Image.Resampling.LANCZOS), scale
    return pil_image, 1.0

def adaptive_tile_for_resolution(resolution):
    W, H = resolution
    long_edge = max(W, H)
    
    if long_edge > 4000: tile = MAX_TILE 
    elif long_edge > 2000: tile = DEFAULT_TILE
    elif long_edge > 1000: tile = DEFAULT_TILE
    else: tile = max(MIN_TILE, DEFAULT_TILE//2) 

    tile_pad = getattr(SR_MODEL, 'tile_pad', DEFAULT_TILE_PAD)
    
    return int(tile), int(tile_pad)

def pad_to_multiple(pil_image, multiple=4):
    W, H = pil_image.size
    pad_W = (multiple - (W % multiple)) % multiple
    pad_H = (multiple - (H % multiple)) % multiple
    if pad_W == 0 and pad_H == 0: return pil_image, 0, 0
    new_W, new_H = W+pad_W, H+pad_H
    padded_img = Image.new(pil_image.mode, (new_W,new_H), color=(0,0,0))
    padded_img.paste(pil_image, (0,0))
    return padded_img, pad_W, pad_H
    
def post_process_color_correction(pil_image, factor=1.2):
    enhancer = ImageEnhance.Color(pil_image)
    return enhancer.enhance(factor)

def reconstruct_logo(elements_with_masks, target_size):
    target_W, target_H = target_size
    reconstructed_img = Image.new('RGBA', target_size, (0, 0, 0, 0))

    for color, mask_img in elements_with_masks:
        upscaled_mask = mask_img.resize(target_size, Image.Resampling.LANCZOS)
        color_layer = Image.new('RGB', target_size, color)
        r, g, b = color_layer.split()
        element_rgba = Image.merge('RGBA', (r, g, b, upscaled_mask))
        reconstructed_img = Image.alpha_composite(reconstructed_img, element_rgba)

    return reconstructed_img.convert("RGBA")

def extract_logo_elements_and_colors(pil_image_rgba, tolerance=15, blur_radius_for_masks=2, mask_threshold=128):
    img_rgb = pil_image_rgba.convert("RGB")
    data = np.array(img_rgb)
    W, H = pil_image_rgba.size

    alpha_channel = pil_image_rgba.split()[-1]
    alpha_data = np.array(alpha_channel)

    unique_colors = []
    color_masks_map = {}

    simplified_img = img_rgb.filter(ImageFilter.GaussianBlur(radius=2))
    simplified_data = np.array(simplified_img)

    for y in range(H):
        for x in range(W):
            pixel_rgb = tuple(simplified_data[y, x].astype(np.int16)) 
            alpha_val = alpha_data[y, x]

            if alpha_val > 0: 
                found_match = False
                for uc_idx, (uc_rgb_stored, uc_mask_ref) in enumerate(unique_colors):
                    uc_rgb_stored_int = np.array(uc_rgb_stored).astype(np.int16) 
                    
                    if all(abs(c1 - c2) <= 25 for c1, c2 in zip(pixel_rgb, uc_rgb_stored_int)):
                        draw = ImageDraw.Draw(color_masks_map[uc_idx])
                        draw.point((x,y), fill=255)
                        found_match = True
                        break
                if not found_match:
                    new_mask = Image.new('L', (W, H), 0)
                    draw = ImageDraw.Draw(new_mask)
                    draw.point((x,y), fill=255)
                    unique_colors.append((pixel_rgb, new_mask))
                    color_masks_map[len(unique_colors)-1] = new_mask

    final_elements = []
    for uc_idx, (simplified_color, mask_img) in enumerate(unique_colors):
        mask_np = np.array(mask_img)
        masked_pixels = data[mask_np > 0]
        if masked_pixels.size > 0:
            exact_color = tuple(np.mean(masked_pixels, axis=0).astype(np.uint8))
            
            refined_mask = mask_img.filter(ImageFilter.GaussianBlur(radius=2))
            refined_mask = refined_mask.point(lambda p: 255 if p > 100 else 0, mode='L')
            
            final_elements.append((exact_color, refined_mask))
    
    return final_elements


def upscale_logo_elements(pil_image_body, original_alpha_channel):
    original_W, original_H = pil_image_body.size
    target_scale = SR_MODEL.scale
    target_W, target_H = original_W * target_scale, original_H * target_scale
    
    pil_image_for_sr = pil_image_body.convert("RGB") 

    if original_alpha_channel is None: 
        print("No original alpha channel detected. Falling back to SR model and converting black background to transparent.")
        fallback_img_rgb, analysis = SR_MODEL_upscale_fallback(pil_image_for_sr)
        upscaled_img = fallback_img_rgb.convert("RGBA")
        
        data = np.array(upscaled_img)
        r, g, b, a = data.T 
        black_mask = (r < 10) & (g < 10) & (b < 10)        
        data[black_mask.T] = (0, 0, 0, 0)
        upscaled_img = Image.fromarray(data)
        
        return upscaled_img, analysis

    print("Alpha channel found. Using logo reconstruction for edges for smooth edges and colors preservations")
    
    r,g,b = pil_image_body.split()
    pil_image_rgba_for_extraction = Image.merge("RGBA", (r,g,b, original_alpha_channel))
    
    elements_with_masks = extract_logo_elements_and_colors(
        pil_image_rgba_for_extraction, 
        tolerance=25,
        blur_radius_for_masks=2,
        mask_threshold=100
    )

    if not elements_with_masks:
        print("Logo element detection failed. Falling back to full SR model with original alpha.")
        fallback_img_rgb, sr_analysis = SR_MODEL_upscale_fallback(pil_image_for_sr)
        upscaled_img = enforce_alpha_transparency(fallback_img_rgb, original_alpha_channel)
        return upscaled_img, sr_analysis

    ai_enhanced_elements = elements_with_masks 

    reconstructed_logo = reconstruct_logo(
        ai_enhanced_elements,
        (target_W, target_H)
    )
    
    return reconstructed_logo, analyze_image(reconstructed_logo)

def SR_MODEL_upscale_fallback(pil_image):
    scale = SR_MODEL.scale

    pre_img, pre_scale = preprocess_for_sr(pil_image)
    padded_img, pad_W, pad_H = pad_to_multiple(pre_img, multiple=SR_MODEL.scale)
    pre_img = padded_img
    
    img_for_sr = np.array(pre_img)
    
    tile, tile_pad = adaptive_tile_for_resolution(pre_img.size)
    
    if hasattr(SR_MODEL, 'tile'):
        SR_MODEL.tile = tile
        SR_MODEL.tile_pad = tile_pad
    
    sr_img_np = None
    tried = 0
    while tried < 3:
        try:
            with torch.no_grad():
                sr_img_np, _ = SR_MODEL.enhance(img_for_sr, outscale=SR_MODEL.scale)
            break
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() and torch.cuda.is_available():
                torch.cuda.empty_cache()
                import cv2
                W,H = img_for_sr.shape[1], img_for_sr.shape[0]
                img_for_sr = cv2.resize(img_for_sr, (max(256,int(W*0.75)), max(256,int(H*0.75))), interpolation=cv2.INTER_AREA)
                if hasattr(SR_MODEL, 'tile'):
                    SR_MODEL.tile = max(MIN_TILE,int(tile*0.5))
                    SR_MODEL.tile_pad = max(5,int(tile_pad*0.5))
                tried += 1
                continue
            else: 
                raise
    if sr_img_np is None: raise RuntimeError("SR model failed")
    
    final_img = Image.fromarray(sr_img_np)
    final_img = post_process_color_correction(final_img, factor=1.25)
    
    if pad_W>0 or pad_H>0:
        final_img = final_img.crop((0,0,final_img.width-pad_W*SR_MODEL.scale, final_img.height-pad_H*SR_MODEL.scale))
        
    return final_img, analyze_image(final_img)


def process_image_pipeline(image_path):
    original_img_body, original_alpha_channel = read_image(image_path)
    print(f"    -> Upscaling 4x...")
    upscaled_img, analysis = upscale_logo_elements(original_img_body, original_alpha_channel)
        
    return {"original": original_img_body, "original_alpha": original_alpha_channel, "upscaled": upscaled_img, "analysis": analysis}

def create_header(text, width, height, font_size=30):
    try: font = ImageFont.truetype("arial.ttf", font_size)
    except: font = ImageFont.load_default()
    img = Image.new('RGB', (width,height), color='#1e1e1e')
    d = ImageDraw.Draw(img)
    d.text((width/2, height/2), text, fill=(255,255,255), font=font, anchor="mm")
    return img

def create_checkerboard_tile(W, H, tile_size=40, color1=(204, 204, 204, 255), color2=(153, 153, 153, 255)):
    tile = Image.new('RGBA', (tile_size * 2, tile_size * 2))
    draw = ImageDraw.Draw(tile)
    draw.rectangle([0, 0, tile_size, tile_size], fill=color1)
    draw.rectangle([tile_size, tile_size, tile_size * 2, tile_size * 2], fill=color1)
    draw.rectangle([tile_size, 0, tile_size * 2, tile_size], fill=color2)
    draw.rectangle([0, tile_size, tile_size, tile_size * 2], fill=color2)
    checkerboard = Image.new('RGBA', (W, H))
    for x in range(0, W, tile.width):
        for y in range(0, H, tile.height):
            checkerboard.paste(tile, (x, y))
    return checkerboard

def save_enhanced_image_with_alpha(pil_img, output_path):
    if pil_img.mode != "RGBA": pil_img = pil_img.convert("RGBA")
    pil_img.save(output_path)

def stack_and_save_images(stages, output_path, spacing=20):
    upscaled_img = stages["upscaled"]
    
    W_full, H_full = upscaled_img.size
    original_resized_for_display = stages["original"].resize((W_full,H_full), Image.Resampling.LANCZOS)
    original_resized_with_alpha = enforce_alpha_transparency(original_resized_for_display, stages["original_alpha"])
    
    images_to_stack = [
        original_resized_with_alpha,
        upscaled_img
    ]

    header_height = 80
    headers_text = ["Original (enhanced to match upscaled image dimension )", "Upscaled Result (4x)"]
    header_images = [create_header(text, W_full, header_height).convert("RGBA") for text in headers_text]

    total_width = W_full * 2 + spacing * 1
    total_height = header_height + H_full
    
    final_stack = Image.new("RGBA", (total_width, total_height), (0,0,0,0))
    
    checkerboard_bg = create_checkerboard_tile(total_width, H_full)
    final_stack.paste(checkerboard_bg, (0, header_height))
    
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
    TEST_FOLDER = "upscayl"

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

        output_suffixes = [
            '_enhanced_4x.png', '_enhanced_4x.jpg', '_upscaled.jpg', '.upscaled.png', '_enhanced.png',
            '_stacked_comparison.png'
        ] 
        
        image_paths = [p for p in all_paths if not any(p.lower().endswith(suffix) for suffix in output_suffixes)]
        image_paths = [p for p in image_paths if not any(s in os.path.basename(p).lower() for s in ['stacked', 'comparison'])] 
        
        image_paths.sort(key=natural_sort_key)

        if not image_paths:
            print(f"No original images found in '{TEST_FOLDER}'.")
        else:
            print(f"Found {len(image_paths)} original image(s) to process in '{TEST_FOLDER}'.")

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
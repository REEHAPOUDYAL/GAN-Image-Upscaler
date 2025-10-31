import os
import time
from glob import glob
import traceback
import re
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageEnhance, ImageFilter
import torch
import cv2 
import subprocess 
from wand.image import Image as WandImage 
from wand.color import Color as WandColor 

try:
    from basicsr.archs.rrdbnet_arch import RRDBNet
    HAS_BASR_MODEL = True
except ImportError:
    HAS_BASR_MODEL = False
    class RRDBNet:
        def __init__(self, *args, **kwargs):
            pass
        def __call__(self, x):
            raise NotImplementedError("RRDBNet (basicsr) is not installed.")
    
MODEL_WEIGHT_PATH = 'realesrgan-x4plus.pth' 
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
TEST_FOLDER = "testt" 
USE_FP16 = DEVICE.type == 'cuda'

MAX_PRE_SR_LONG_EDGE = 1500
MIN_TILE = 64
MAX_TILE = 512
DEFAULT_TILE = 256
DEFAULT_TILE_PAD = 24 

class UpscaylWrapper:
    def __init__(self, model, scale=4):
        self.model = model
        self.scale = scale
        self.tile = DEFAULT_TILE
        self.tile_pad = DEFAULT_TILE_PAD 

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
        if (y_coords.size == 0) or ((y_coords[-1] + tile) < H): y_coords = np.append(y_coords, H - tile)
        if (x_coords.size == 0) or ((x_coords[-1] + tile) < W): x_coords = np.append(x_coords, W - tile)
        y_coords = np.unique(np.clip(y_coords, 0, H-1))
        x_coords = np.unique(np.clip(x_coords, 0, W-1))
        
        dtype = torch.float16 if USE_FP16 else torch.float32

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
                img_tensor = img_tensor.to(DEVICE).to(dtype)
                with torch.no_grad():
                    out_tile = self.model(img_tensor).clamp(0,1) 
                out_tile = (out_tile.to(torch.float32).squeeze(0).permute(1,2,0).cpu().numpy().clip(0,1)*255).astype(np.uint8)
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

SR_MODEL = None
if HAS_BASR_MODEL:
    try:
        ckpt = torch.load(MODEL_WEIGHT_PATH, map_location=DEVICE)
        state_dict = ckpt.get('params_ema') or ckpt.get('params') or ckpt
        
        NET_ARCH = RRDBNet(num_in_ch=3, num_out_ch=3, num_feat=64, num_block=23, num_grow_ch=32, scale=4)
        
        new_state_dict = {k.replace('model.', ''): v for k, v in state_dict.items()}
        NET_ARCH.load_state_dict(new_state_dict, strict=True)
        NET_ARCH.eval().to(DEVICE)
        
        if USE_FP16:
            NET_ARCH.half()
            print("Model converted to FP16")
            
        SR_MODEL = UpscaylWrapper(NET_ARCH)
        print(f"Loaded Super Resolution model on {DEVICE} for best results.") 

    except Exception as e:
        print(f"Failed loading the model {type(e).__name__}. Fallback to Lanczos.")
        HAS_BASR_MODEL = False

if not HAS_BASR_MODEL:
    class DummyUpscaylWrapper:
        def __init__(self, scale=4): self.scale = scale
        def enhance(self, img_np, outscale=None):
            return cv2.resize(img_np, (img_np.shape[1]*self.scale, img_np.shape[0]*self.scale), interpolation=cv2.INTER_LANCZOS4), None
    SR_MODEL = DummyUpscaylWrapper(scale=4)

def read_image(image_path):
    with Image.open(image_path) as img:
        img.load()
        has_alpha = img.mode in ["RGBA", "LA"]
        alpha_channel = None
        
        if has_alpha:
            alpha_channel = img.split()[-1] 
            img = img.convert("RGB") 
        elif img.mode != "RGB":
            img = img.convert("RGB")
        return img.copy(), alpha_channel.copy() if alpha_channel else None 

def enforce_alpha_transparency(pil_img_rgb_upscaled, original_alpha_channel_raw):
    pil_img_rgba = pil_img_rgb_upscaled.convert("RGBA")
    if original_alpha_channel_raw is not None:
        W, H = pil_img_rgba.size
        scaled_alpha = original_alpha_channel_raw.resize((W, H), Image.Resampling.LANCZOS)
        
        r, g, b, _ = pil_img_rgba.split()
        pil_img_rgba = Image.merge("RGBA", (r, g, b, scaled_alpha))
    
    return pil_img_rgba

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
    
def transfer_color_from_source(target_img, source_img):
    return target_img

def SR_MODEL_upscale_fallback(pil_image):
    scale = SR_MODEL.scale
    pre_img, pre_scale = preprocess_for_sr(pil_image)
    
    if HAS_BASR_MODEL:
        padded_img, pad_W, pad_H = pad_to_multiple(pre_img, multiple=SR_MODEL.scale)
    else:
        padded_img, pad_W, pad_H = pre_img, 0, 0
        
    if HAS_BASR_MODEL:
        temp_path = os.path.join(TEST_FOLDER, 'temp_input_for_sr.png')
        padded_img.save(temp_path)
        img_for_sr = cv2.imread(temp_path, cv2.IMREAD_COLOR)
        img_for_sr = cv2.cvtColor(img_for_sr, cv2.COLOR_BGR2RGB)
        os.remove(temp_path)
    else:
        img_for_sr = np.array(padded_img)

    tile, tile_pad = adaptive_tile_for_resolution(padded_img.size)
    
    if HAS_BASR_MODEL:
        SR_MODEL.tile = tile
        SR_MODEL.tile_pad = tile_pad
    
    sr_img_np = None
    tried = 0
    while tried < 3:
        try:
            if HAS_BASR_MODEL:
                with torch.no_grad():
                    sr_img_np, _ = SR_MODEL.enhance(img_for_sr, outscale=SR_MODEL.scale)
            else:
                sr_img_np, _ = SR_MODEL.enhance(img_for_sr, outscale=SR_MODEL.scale)
            break
        except RuntimeError as e:
            if 'out of memory' in str(e).lower() and torch.cuda.is_available() and HAS_BASR_MODEL:
                torch.cuda.empty_cache()
                W,H = img_for_sr.shape[1], img_for_sr.shape[0]
                img_for_sr = cv2.resize(img_for_sr, (max(256,int(W*0.75)), max(256,int(H*0.75))), interpolation=cv2.INTER_AREA)
                SR_MODEL.tile = max(MIN_TILE,int(tile*0.5))
                SR_MODEL.tile_pad = max(5,int(tile_pad*0.5))
                tried += 1
                continue
            else: 
                raise
    if sr_img_np is None: raise RuntimeError("SR model failed to produce output.")
    final_img = Image.fromarray(sr_img_np)
    if pad_W>0 or pad_H>0:
        final_img = final_img.crop((0,0,final_img.width-pad_W*SR_MODEL.scale, final_img.height-pad_H*SR_MODEL.scale))
    analysis = {"resolution": final_img.size, "is_low_res": final_img.width * final_img.height < 1000000, "quality": "HIGH_QUALITY"} 
    return final_img, analysis


def upscale_logo_elements(pil_image_body_rgb, original_alpha_channel_raw):
    pil_image_for_sr = pil_image_body_rgb.convert("RGB") 
    sr_result_rgb_pil, sr_analysis = SR_MODEL_upscale_fallback(pil_image_for_sr)  
    final_color_rgb_pil = transfer_color_from_source(sr_result_rgb_pil, pil_image_body_rgb)
    
    if original_alpha_channel_raw is None: 
        print("No alpha channel detected")
        upscaled_img = final_color_rgb_pil.convert("RGBA")
        data = np.array(upscaled_img)
        r, g, b, a = data.T 
        black_mask = (r < 10) & (g < 10) & (b < 10)        
        data[black_mask.T] = (0, 0, 0, 0) 
        upscaled_img = Image.fromarray(data)
        
        return upscaled_img, sr_analysis
    else:
        print("Alpha channel found.")
        upscaled_img = enforce_alpha_transparency(final_color_rgb_pil, original_alpha_channel_raw)
        return upscaled_img, sr_analysis

def process_image_pipeline(image_path):
    original_img_body, original_alpha_channel = read_image(image_path)
    print(f"Upscaling {SR_MODEL.scale}x (Model: {'RRDBNet' if HAS_BASR_MODEL else 'Lanczos Fallback'})")
    upscaled_img, analysis = upscale_logo_elements(original_img_body, original_alpha_channel)
    return {"original": original_img_body, "original_alpha": original_alpha_channel, "upscaled": upscaled_img, "analysis": analysis}

class Upscaler:
    def __init__(self, scale: int = 4, resize_width: int = None, resize_height: int = None):
        if not SR_MODEL:
             raise RuntimeError("SR Model not loaded. Check prerequisites and model weights.")
        self.scale = scale
        self.resize_width = resize_width
        self.resize_height = resize_height
        SR_MODEL.scale = scale

    def trim_and_pad(self, input_path: str, output_path: str, border_size: int = 5):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found for trimming: {input_path}")
            
        print(f"Trimming {os.path.basename(input_path)} with {border_size}px padding...")
        try:
            temp_output_path = output_path + ".temp_trim.png"
            command = [
                'convert', 
                input_path, 
                '-trim', 
                '-bordercolor', 'transparent', 
                '-border', str(border_size), 
                temp_output_path
            ]
            subprocess.run(command, check=True, capture_output=True, text=True)
            os.replace(temp_output_path, output_path)
            print(f"Successfully trimmed and padded. Saved to: {output_path}")
            return output_path
        
        except FileNotFoundError:
            print("ImageMagick not found.")
            print("Skipping trimming step.")
            return input_path
        except subprocess.CalledProcessError as e:
            print(f"Error during trimming command: {e}")
            print(f"Command output: {e.stdout}\nError: {e.stderr}")
            Image.open(input_path).save(output_path)
            return output_path
        except Exception as e:
            print(f"An unexpected error occurred during trimming: {e}")
            Image.open(input_path).save(output_path)
            return output_path

    def adaptive_resize(self, pil_image: Image.Image, output_path: str):
        target_w, target_h = self.resize_width, self.resize_height
        
        if target_w is None or target_h is None:
            pil_image.save(output_path)
            return output_path

        original_w, original_h = pil_image.width, pil_image.height
        ratio_w = target_w / original_w
        ratio_h = target_h / original_h
        scale_ratio = min(ratio_w, ratio_h)
        new_proportional_w = int(original_w * scale_ratio)
        new_proportional_h = int(original_h * scale_ratio)
        resized_img = pil_image.resize((new_proportional_w, new_proportional_h), Image.Resampling.LANCZOS)
        canvas = Image.new('RGBA', (target_w, target_h), (0, 0, 0, 0))
        offset_x = (target_w - resized_img.width) // 2
        offset_y = (target_h - resized_img.height) // 2            
        canvas.paste(resized_img, (offset_x, offset_y), resized_img) 
        canvas.save(output_path)
        print(f"Adaptive resized and centered to: {target_w}x{target_h}")
        print(f"Final Logo Size: {resized_img.width}x{resized_img.height}")
        return output_path
    
    def process(self, input_path: str, output_dir: str):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")
        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.basename(input_path)
        upscale_start_time = time.time()
        print("Starting Upscale process")
        stages = process_image_pipeline(input_path)
        upscaled_img = stages["upscaled"]
        print(f"Upscale done in {time.time() - upscale_start_time:.2f}s")
        temp_upscaled_path = os.path.join(output_dir, f"temp_{base_name}_upscaled.png")
        upscaled_img.save(temp_upscaled_path)
        trimmed_path = os.path.join(output_dir, f"temp_{base_name}_trimmed.png")
        trimmed_path = self.trim_and_pad(temp_upscaled_path, trimmed_path, border_size=5)
        final_img = Image.open(trimmed_path).convert("RGBA")
        if os.path.exists(temp_upscaled_path): os.remove(temp_upscaled_path)
        final_output_path = os.path.join(output_dir, f"{os.path.splitext(base_name)[0]}_upscaled_final.png")
        
        if self.resize_width is not None and self.resize_height is not None:
            final_output_path = self.adaptive_resize(final_img, final_output_path)
            if os.path.exists(trimmed_path) and trimmed_path != final_output_path: os.remove(trimmed_path)
        else:
            if trimmed_path != final_output_path:
                final_img.save(final_output_path)
                if os.path.exists(trimmed_path): os.remove(trimmed_path)
            print(f"Final upscaled image saved to: {final_output_path}")

        print(f"Original: {stages['original'].size} → Upscaled: {stages['upscaled'].size} → Final: {final_img.size}")
        return final_output_path

def natural_sort_key(s):
    filename = os.path.basename(s)
    return [int(text) if text.isdigit() else text.lower() for text in re.split(r'(\d+)', filename)]

if __name__ == "__main__":
    INPUT_FOLDER = "testt"
    OUTPUT_FOLDER = os.path.join(INPUT_FOLDER, "final_upscaled")
    IMAGE_EXTENSIONS = ["jpg", "jpeg", "png"]
    upscaler = Upscaler(scale=4) 
    all_images = []
    for ext in IMAGE_EXTENSIONS:
        all_images.extend(glob(os.path.join(INPUT_FOLDER, f"*.{ext}")))
        all_images.extend(glob(os.path.join(INPUT_FOLDER, f"*.{ext.upper()}")))

    output_suffixes = [
        '_enhanced_4x.png', '_enhanced_4x.jpg', '_upscaled.jpg', '.upscaled.png', '_enhanced.png',
        '_stacked_comparison.png', '_upscaled_final.png', '.temp_trim.png', '_trimmed.png'
    ] 
    
    image_paths = [p for p in all_images if not any(p.lower().endswith(suffix) for suffix in output_suffixes)]
    image_paths.sort(key=natural_sort_key)
    if not image_paths:
        print(f"No original images found in {INPUT_FOLDER}.")
        print("Note: Output files from previous runs are filtered out.")
    else:
        print(f"Found {len(image_paths)} original image(s) to process.")
        
        for img_path in image_paths:
            base_name = os.path.basename(img_path)
            print(f"\nProcessing: {base_name}")
            start_time = time.time()
            try:
                final_output_path = upscaler.process(img_path, OUTPUT_FOLDER)
                elapsed = time.time() - start_time
                print(f"Processing time for {base_name}: {elapsed:.2f}s")
                print(f"Final file location: {final_output_path}")
            except Exception as e:
                print(f"Error processing {base_name}: {repr(e)}")

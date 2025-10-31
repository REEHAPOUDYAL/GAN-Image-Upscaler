from wand.image import Image
from wand.color import Color
import os
from glob import glob
import time

class LogoPreprocessor:
    def __init__(self, default_size=(512, 512)):
        self.default_size = default_size

    def preprocess(self, input_path: str, output_path: str, width: int = None, height: int = None, upscale_ratio: float = None):
        if not os.path.exists(input_path):
            raise FileNotFoundError(f"Input file not found: {input_path}")

        target_w, target_h = self.default_size
        with Image(filename=input_path) as img:
            original_w, original_h = img.width, img.height

            ratio_w = target_w / original_w
            ratio_h = target_h / original_h
            scale_ratio = min(ratio_w, ratio_h)
            new_proportional_w = int(original_w * scale_ratio)
            new_proportional_h = int(original_h * scale_ratio)

            img.adaptive_resize(new_proportional_w, new_proportional_h)
            canvas = Image(width=target_w, height=target_h, background=Color('transparent'))
            offset_x = (target_w - img.width) // 2
            offset_y = (target_h - img.height) // 2
            
            canvas.composite(img, left=offset_x, top=offset_y)
            processed_w, processed_h = canvas.width, canvas.height
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            canvas.save(filename=output_path)
            
            print(f"Adaptive resized and centered logo saved to: {output_path}")
            print(f"Original: {original_w}x{original_h} → Canvas: {processed_w}x{processed_h} (Logo Size: {img.width}x{img.height})")


if __name__ == "__main__":
    INPUT_FOLDER = "testt"
    OUTPUT_FOLDER = os.path.join(INPUT_FOLDER, "processed")
    IMAGE_EXTENSIONS = ["jpg", "jpeg", "png"]

    processor = LogoPreprocessor()

    all_images = []
    for ext in IMAGE_EXTENSIONS:
        all_images.extend(glob(os.path.join(INPUT_FOLDER, f"*.{ext}")))
        all_images.extend(glob(os.path.join(INPUT_FOLDER, f"*.{ext.upper()}")))

    if not all_images:
        print(f"No images found in {INPUT_FOLDER}.")
    else:
        print(f"Found {len(all_images)} image(s) to process.")
        for img_path in all_images:
            base_name = os.path.basename(img_path)
            output_path = os.path.join(OUTPUT_FOLDER, base_name)
            start_time = time.time()
            processor.preprocess(img_path, output_path)
            elapsed = time.time() - start_time
            print(f"Processing time for {base_name}: {elapsed:.2f}s\n")

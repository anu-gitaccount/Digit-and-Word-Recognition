import os
import random
import string
from PIL import Image, ImageDraw, ImageFont, ImageFilter
import numpy as np

def random_word(length=5):
    """Generate random uppercase word (no confusing chars 0,O,I,l)"""
    chars = 'ABCDEFGHJKLMNPQRSTUVWXYZ23456789'
    return ''.join(random.choices(chars, k=length))

def add_noise(image, intensity=30):
    """Add random noise to image"""
    pixels = np.array(image)
    noise = np.random.randint(-intensity, intensity, pixels.shape, dtype=np.int16)
    noisy = np.clip(pixels + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(noisy)

def add_lines(image, num_lines=3):
    """Draw random lines across image"""
    draw = ImageDraw.Draw(image)
    w, h = image.size
    for _ in range(num_lines):
        x1 = random.randint(0, w)
        y1 = random.randint(0, h)
        x2 = random.randint(0, w)
        y2 = random.randint(0, h)
        draw.line((x1, y1, x2, y2), fill=random.randint(50, 150), width=random.randint(1, 3))
    return image

def warp_image(image):
    """Apply slight perspective warp (simulate distortion)"""
    w, h = image.size
    dx = random.randint(-5, 5)
    dy = random.randint(-5, 5)
    points_src = np.float32([[0,0], [w,0], [0,h], [w,h]])
    points_dst = np.float32([
        [dx, dy], [w-dx, dy], [dx, h-dy], [w-dx, h-dy]
    ])
    M = cv2.getPerspectiveTransform(points_src, points_dst)
    warped = cv2.warpPerspective(np.array(image), M, (w, h))
    return Image.fromarray(warped)

def generate_captcha(text, size=(200, 80), output_path=None):
    """Generate a CAPTCHA image with given text"""
    # Create blank image (white background)
    img = Image.new('L', size, color=255)
    draw = ImageDraw.Draw(img)

    # Load a font (system default, fallback)
    try:
        font = ImageFont.truetype("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", 36)
    except:
        font = ImageFont.load_default()

    # Draw text with random slight offset
    w, h = size
    bbox = draw.textbbox((0,0), text, font=font)
    text_w = bbox[2] - bbox[0]
    text_h = bbox[3] - bbox[1]
    x = (w - text_w) // 2 + random.randint(-5, 5)
    y = (h - text_h) // 2 + random.randint(-5, 5)
    draw.text((x, y), text, fill=random.randint(30, 80), font=font)

    # Apply distortions
    img = add_lines(img, num_lines=random.randint(2, 5))
    img = add_noise(img, intensity=20)
    if random.random() > 0.5:
        img = img.filter(ImageFilter.GaussianBlur(radius=random.uniform(0.3, 0.8)))
    img = warp_image(img)

    # Save
    if output_path:
        img.save(output_path)
    return img

def generate_batch(num_images=100, output_dir="captcha_dataset"):
    """Generate many CAPTCHA images with corresponding labels"""
    os.makedirs(output_dir, exist_ok=True)
    labels = []
    for i in range(num_images):
        word = random_word(length=random.randint(4, 6))
        filename = f"captcha_{i:04d}.png"
        filepath = os.path.join(output_dir, filename)
        generate_captcha(word, output_path=filepath)
        labels.append(f"{filename},{word}")
    # Save labels.txt for training
    with open(os.path.join(output_dir, "labels.txt"), "w") as f:
        f.write("\n".join(labels))
    print(f"Generated {num_images} CAPTCHAs in '{output_dir}'")
    print("Labels saved to labels.txt")

if __name__ == "__main__":
    import cv2  # for warp (need opencv-python)
    generate_batch(num_images=200, output_dir="captcha_dataset")
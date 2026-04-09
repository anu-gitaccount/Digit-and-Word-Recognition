import pytesseract
from PIL import Image, ImageEnhance, ImageFilter
import cv2
import numpy as np
import os

class WordPredictor:
    def __init__(self):
        # Tesseract is lightweight – no heavy model loading
        pass

    def preprocess_image(self, image_path):
        """Apply preprocessing to enhance CAPTCHA readability"""
        # Read image with OpenCV
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            return image_path  # fallback

        # 1. Resize to make characters larger (if too small)
        h, w = img.shape
        if h < 50 or w < 200:
            scale = max(50/h, 200/w)
            new_w = int(w * scale)
            new_h = int(h * scale)
            img = cv2.resize(img, (new_w, new_h), interpolation=cv2.INTER_CUBIC)

        # 2. Remove noise with bilateral filter
        img = cv2.bilateralFilter(img, 9, 75, 75)

        # 3. Increase contrast using CLAHE
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8))
        img = clahe.apply(img)

        # 4. Binarize with Otsu threshold
        _, img = cv2.threshold(img, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

        # 5. Optional: Invert if text is white on dark (uncomment if needed)
        # img = cv2.bitwise_not(img)

        # Save to temporary file
        temp_path = "temp_preprocessed.png"
        cv2.imwrite(temp_path, img)
        return temp_path

    def predict(self, image_path):
        print("🔍 Scanning image with Tesseract OCR...")
        try:
            # Preprocess the image
            processed_path = self.preprocess_image(image_path)

            # Open preprocessed image
            img = Image.open(processed_path)

            # Tesseract configuration for single word/line CAPTCHA
            # --psm 7 = treat image as a single text line
            # --psm 8 = single word (often better for CAPTCHAs)
            # --oem 3 = default LSTM engine
            config = '--psm 8 --oem 3 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789'

            text = pytesseract.image_to_string(img, config=config).strip()

            # Clean up temporary file
            if os.path.exists(processed_path) and processed_path != image_path:
                os.remove(processed_path)

            if text:
                return text
            return "No text detected"

        except Exception as e:
            return f"Error reading image: {e}"
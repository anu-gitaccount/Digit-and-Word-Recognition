from PIL import Image, ImageDraw, ImageFont
from predict import lazy_predict_word
import os

# Create a test image (like the synthetic dataset)
img = Image.new('L', (128, 32), color=255)
draw = ImageDraw.Draw(img)
draw.text((10, 8), "hello", fill=0, font=ImageFont.load_default())
img.save("test_word.png")
# Predict
result = lazy_predict_word("test_word.png")
print("Prediction:", result)
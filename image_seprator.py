import cv2
import numpy as np
import os

def extract_tables(image_path, output_dir='extracted_tables'):
    # Read image
    img = cv2.imread(image_path)
    if img is None:
        print(f"Error: Could not read image from '{image_path}'")
        return

    # Convert to grayscale and invert
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 200, 255, cv2.THRESH_BINARY_INV)

    # Find contours
    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    # Filter contours by area (adjust min_area based on your image size)
    min_area = 15000  # Lower if tables are small, raise if noise is detected
    table_contours = [c for c in contours if cv2.contourArea(c) > min_area]

    # Sort by Y position (top to bottom)
    table_contours = sorted(table_contours, key=lambda c: cv2.boundingRect(c)[1])

    # Create output directory
    os.makedirs(output_dir, exist_ok=True)

    for i, cnt in enumerate(table_contours):
        x, y, w, h = cv2.boundingRect(cnt)
        # Add a small margin
        margin = 10
        x = max(0, x - margin)
        y = max(0, y - margin)
        w = min(img.shape[1] - x, w + 2*margin)
        h = min(img.shape[0] - y, h + 2*margin)

        table_img = img[y:y+h, x:x+w]
        out_path = os.path.join(output_dir, f'table_{i+1}.png')
        cv2.imwrite(out_path, table_img)
        print(f"Saved {out_path}")

    print(f"\nFound {len(table_contours)} tables. If the number is not 8, adjust 'min_area' in the script.")

if __name__ == '__main__':
    extract_tables('table.png')   # <-- change to your image filename
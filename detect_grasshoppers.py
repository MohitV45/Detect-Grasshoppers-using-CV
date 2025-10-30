import cv2
import numpy as np

def detect_grasshoppers(img_path, min_area=1000, max_area=50000):
    img = cv2.imread(img_path)
    if img is None:
        raise FileNotFoundError(f"Cannot load image: {img_path}")

    # Convert to HSV (better for separating greens and browns)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

    # Mask for non-green colors (grasshoppers tend to be brown/yellow/grayish)
    lower_non_green = np.array([0, 0, 0])
    upper_non_green = np.array([179, 255, 180])
    mask = cv2.inRange(hsv, lower_non_green, upper_non_green)

    # Morphological cleanup to remove small noise
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7,7))
    clean = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel, iterations=2)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel, iterations=2)

    # Find contours (each possible grasshopper)
    contours, _ = cv2.findContours(clean, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    detected = img.copy()
    count = 0

    for cnt in contours:
        area = cv2.contourArea(cnt)
        if min_area <= area <= max_area:
            x, y, w, h = cv2.boundingRect(cnt)
            cv2.rectangle(detected, (x, y), (x+w, y+h), (0, 255, 0), 3)
            count += 1

    # Draw black box for text
    text = f"Grasshoppers Detected: {count}"
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 1, 3)
    cv2.rectangle(detected, (10, 10), (30 + tw, 60), (0, 0, 0), -1)
    cv2.putText(detected, text, (15, 50),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (255,255,255), 3, cv2.LINE_AA)

    return img, detected, count

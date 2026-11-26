import cv2
import numpy as np

def apply_mask(image, bbox, label):
    x1, y1, x2, y2 = bbox

    overlay = image.copy()
    mask = np.zeros(image.shape[:2], dtype=np.uint8)

    # Fill slot region
    mask[y1:y2, x1:x2] = 255

    # Color choice
    if label == 0:      # Positive → Blue
        color = (255, 0, 0)
    else:               # Negative → Purple
        color = (128, 0, 128)

    colored_mask = np.zeros_like(image)
    colored_mask[mask == 255] = color

    # Blend mask
    cv2.addWeighted(colored_mask, 0.4, overlay, 0.6, 0, overlay)

    return overlay

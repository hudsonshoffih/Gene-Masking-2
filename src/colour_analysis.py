import cv2
import numpy as np

def mean_lab_a(image, bbox):
    x1, y1, x2, y2 = bbox
    crop = image[y1:y2, x1:x2]

    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)
    a_channel = lab[:, :, 1]

    return np.mean(a_channel)

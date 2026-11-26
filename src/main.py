import cv2
from detect import detect_slots
from mark_utils import apply_mask
from colour_analysis import mean_lab_a
from plot import plot_slot_intensity

MODEL_PATH = "model/best.pt"
IMAGE_PATH = "input/test.jpg"

image = cv2.imread(IMAGE_PATH)
detections = detect_slots(IMAGE_PATH, MODEL_PATH)

a_values = []
masked_image = image.copy()

# Sort left-to-right → slot order
detections.sort(key=lambda d: d[0])

for i, (x1, y1, x2, y2, cls) in enumerate(detections):
    bbox = (x1, y1, x2, y2)

    masked_image = apply_mask(masked_image, bbox, cls)
    mean_a = mean_lab_a(image, bbox)
    a_values.append(mean_a)

    label = "Positive (Blue)" if cls == 0 else "Negative (Purple)"
    print(f"Slot {i+1}: {label}, Mean a* = {mean_a:.1f}")

# Save final masked image
cv2.imwrite("output/masked_output.jpg", masked_image)

# Plot graph
plot_slot_intensity(a_values)
#run this
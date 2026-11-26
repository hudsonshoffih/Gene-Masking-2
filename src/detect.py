from ultralytics import YOLO

def detect_slots(image_path, model_path):
    model = YOLO(model_path)
    result = model(image_path)[0]

    detections = []
    for box in result.boxes:
        x1, y1, x2, y2 = map(int, box.xyxy[0])
        cls = int(box.cls[0])
        detections.append((x1, y1, x2, y2, cls))

    return detections

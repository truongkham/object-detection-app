from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import matplotlib.pyplot as plt
import urllib.request

# Load model
print("Loading YOLOv8 model...")
model = YOLO('yolov8n.pt')
print("Model loaded!")

# Download a test image
print("\nDownloading test image...")
url = "https://ultralytics.com/images/bus.jpg"
urllib.request.urlretrieve(url, "test_image.jpg")
print("Test image downloaded!")

# Run detection
print("\nRunning object detection...")
results = model("test_image.jpg")

# Get results
result = results[0]
print(f"\nObjects detected: {len(result.boxes)}")

# Print each detection
print("\nDetections:")
for box in result.boxes:
    class_id = int(box.cls[0])
    class_name = model.names[class_id]
    confidence = float(box.conf[0]) * 100
    x1, y1, x2, y2 = box.xyxy[0].tolist()
    print(f"  {class_name}: {confidence:.1f}% "
          f"at [{x1:.0f}, {y1:.0f}, {x2:.0f}, {y2:.0f}]")

# Save result image with boxes
result.save(filename="detection_result.jpg")
print("\nDetection result saved!")

# Show summary
print("\nClass summary:")
class_counts = {}
for box in result.boxes:
    class_name = model.names[int(box.cls[0])]
    class_counts[class_name] = class_counts.get(class_name, 0) + 1

for cls, count in class_counts.items():
    print(f"  {cls}: {count}")
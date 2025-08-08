# Install necessary packages before running:
# pip install roboflow==1.1.63
# pip install supervision==0.25.1
# pip install opencv-python-headless
# pip install matplotlib

from roboflow import Roboflow
import cv2
import supervision as sv
import numpy as np
import matplotlib.pyplot as plt

# Load image
image_path = "glass_007.jpg"

# Connect to Roboflow
rf = Roboflow(api_key="cto2SFwA0t7Z5g5qqOQi")
project = rf.workspace().project("smart-waste-management-h5yif-mwcpw")
model = project.version(1).model

# Make prediction
result = model.predict(image_path, confidence=40, overlap=30).json()
predictions = result["predictions"]

# Print unique detected classes
unique_classes = set(pred["class"] for pred in predictions)
print("Unique Detected Classes:")
for cls in unique_classes:
    print(f"- {cls}")

# Process prediction results
xyxy = []
confidence = []
labels = []
class_ids = []

for pred in predictions:
    x1 = int(pred["x"] - pred["width"] / 2)
    y1 = int(pred["y"] - pred["height"] / 2)
    x2 = int(pred["x"] + pred["width"] / 2)
    y2 = int(pred["y"] + pred["height"] / 2)

    xyxy.append([x1, y1, x2, y2])
    confidence.append(pred["confidence"])
    class_ids.append(0)  # If Roboflow doesn't return class_id, set it to 0
    labels.append(pred["class"])

# Create detections object
detections = sv.Detections(
    xyxy=np.array(xyxy),
    confidence=np.array(confidence),
    class_id=np.array(class_ids)
)

# Read image and convert to RGB
img = cv2.imread(image_path)
image_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

# Annotate image
box_annotator = sv.BoxAnnotator()
label_annotator = sv.LabelAnnotator()

annotated_image = box_annotator.annotate(scene=image_rgb.copy(), detections=detections)
annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)

# Show image
plt.figure(figsize=(10, 10))
plt.imshow(annotated_image)
plt.axis("off")
plt.title("Annotated Image")
plt.show()

# Save output
cv2.imwrite("output.jpg", cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
print("Annotated image saved as output.jpg")

import streamlit as st
from roboflow import Roboflow
import cv2
import supervision as sv
import numpy as np
from PIL import Image
import tempfile
import os

# Set up the Streamlit app
st.set_page_config(page_title="Waste Detection App", layout="centered")
st.title("♻️ Smart Waste Detection with Roboflow")
st.markdown("Upload an image to detect types of waste using a custom trained Roboflow model.")

# File uploader
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    with tempfile.NamedTemporaryFile(delete=False) as tmp_file:
        img_path = tmp_file.name
        tmp_file.write(uploaded_file.read())

    # Show uploaded image
    st.image(Image.open(img_path), caption="Uploaded Image", use_container_width=True)

    # Initialize Roboflow model
    with st.spinner("Running inference..."):
        rf = Roboflow(api_key="cto2SFwA0t7Z5g5qqOQi")
        project = rf.workspace().project("smart-waste-management-h5yif-mwcpw")
        model = project.version(1).model

        # Run prediction
        result = model.predict(img_path, confidence=40, overlap=30).json()
        predictions = result.get("predictions", [])

    if not predictions:
        st.warning("⚠️ No objects detected in the image.")
    else:
        # Display unique classes
        unique_classes = set(pred["class"] for pred in predictions)
        st.write("### Unique Detected Classes:")
        for cls in unique_classes:
            st.write(f"- {cls}")

        # Prepare detection data
        xyxy = []
        confidences = []
        class_ids = []
        labels = []

        class_mapping = {}
        next_id = 0

        for pred in predictions:
            width = pred.get("width", 0)
            height = pred.get("height", 0)

            if width <= 0 or height <= 0:
                continue

            x1 = int(pred["x"] - width / 2)
            y1 = int(pred["y"] - height / 2)
            x2 = int(pred["x"] + width / 2)
            y2 = int(pred["y"] + height / 2)

            xyxy.append([x1, y1, x2, y2])
            confidences.append(pred["confidence"])

            class_name = pred["class"]
            labels.append(class_name)

            if class_name not in class_mapping:
                class_mapping[class_name] = next_id
                next_id += 1
            class_ids.append(class_mapping[class_name])

        # ✅ Extra check: avoid crash if list is empty after skipping bad boxes
        if len(xyxy) == 0:
            st.warning("⚠️ No valid detections with bounding boxes were found.")
        else:
            detections = sv.Detections(
                xyxy=np.array(xyxy),
                confidence=np.array(confidences),
                class_id=np.array(class_ids)
            )

            image = cv2.imread(img_path)
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

            box_annotator = sv.BoxAnnotator()
            label_annotator = sv.LabelAnnotator()

            annotated_image = box_annotator.annotate(scene=image_rgb.copy(), detections=detections)
            annotated_image = label_annotator.annotate(scene=annotated_image, detections=detections, labels=labels)

            # Show the result
            st.image(annotated_image, caption="Annotated Image", use_container_width=True)

            # Save image
            output_path = "output.jpg"
            cv2.imwrite(output_path, cv2.cvtColor(annotated_image, cv2.COLOR_RGB2BGR))
            st.success("✅ Annotated image saved as `output.jpg`")

            with open(output_path, "rb") as f:
                st.download_button("Download Annotated Image", f, file_name="output.jpg", mime="image/jpeg")

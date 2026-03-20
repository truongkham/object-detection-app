import streamlit as st
from ultralytics import YOLO
from PIL import Image
import numpy as np
import cv2
import tempfile
import os

# Load model
@st.cache_resource
def load_model():
    return YOLO('yolov8n.pt')

model = load_model()

# App UI
st.title("🔍 Object Detection App")
st.write("Upload an image to detect objects using YOLOv8!")

# Sidebar settings
st.sidebar.title("Settings")
confidence_threshold = st.sidebar.slider(
    "Confidence Threshold",
    min_value=0.1,
    max_value=1.0,
    value=0.25,
    step=0.05
)

# Show detectable objects
with st.sidebar.expander("80 Detectable Objects"):
    for i, name in model.names.items():
        st.write(f"{i}: {name}")

# Tabs
tab1, tab2 = st.tabs(["Image Detection", "Video Detection"])

# ---- Tab 1: Image Detection ----
with tab1:
    uploaded_file = st.file_uploader(
        "Upload an image",
        type=['jpg', 'jpeg', 'png']
    )

    if uploaded_file is not None:
        # Show original image
        image = Image.open(uploaded_file)
        st.subheader("Original Image:")
        st.image(image, use_column_width=True)

        if st.button("🔍 Detect Objects"):
            with st.spinner("Detecting objects..."):
                # Save temp file
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix='.jpg') as tmp:
                    image.save(tmp.name)
                    tmp_path = tmp.name

                # Run detection
                results = model(
                    tmp_path,
                    conf=confidence_threshold
                )
                result = results[0]

                # Get annotated image
                annotated = result.plot()
                annotated_rgb = cv2.cvtColor(
                    annotated, cv2.COLOR_BGR2RGB)

                # Clean up
                os.unlink(tmp_path)

            # Show results
            st.subheader("Detection Result:")
            st.image(annotated_rgb, use_column_width=True)

            # Show detections
            st.subheader(f"Objects Found: {len(result.boxes)}")

            if len(result.boxes) == 0:
                st.warning("No objects detected! "
                          "Try lowering the confidence threshold.")
            else:
                # Count objects
                class_counts = {}
                detections = []
                for box in result.boxes:
                    class_name = model.names[int(box.cls[0])]
                    confidence = float(box.conf[0]) * 100
                    class_counts[class_name] = \
                        class_counts.get(class_name, 0) + 1
                    detections.append({
                        'Object': class_name,
                        'Confidence': f"{confidence:.1f}%"
                    })

                # Show summary
                col1, col2 = st.columns(2)
                with col1:
                    st.subheader("Summary:")
                    for cls, count in class_counts.items():
                        st.write(f"• **{cls}:** {count}")

                with col2:
                    st.subheader("All Detections:")
                    for d in detections:
                        st.write(f"• {d['Object']}: "
                                f"{d['Confidence']}")

# ---- Tab 2: Video Detection ----
with tab2:
    uploaded_video = st.file_uploader(
        "Upload a video",
        type=['mp4', 'avi', 'mov']
    )

    if uploaded_video is not None:
        st.video(uploaded_video)

        if st.button("🎥 Detect Objects in Video"):
            with st.spinner("Processing video..."):
                # Save temp file
                with tempfile.NamedTemporaryFile(
                    delete=False, suffix='.mp4') as tmp:
                    tmp.write(uploaded_video.read())
                    tmp_path = tmp.name

                # Run detection
                results = model(
                    tmp_path,
                    conf=confidence_threshold,
                    save=True
                )

                os.unlink(tmp_path)

            st.success("Video processed! "
                      "Check runs/detect folder for output!")
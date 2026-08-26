import streamlit as st
import cv2
import numpy as np
from skimage.feature import hog
from skimage import exposure
from PIL import Image

st.title("HOG Feature Extraction Web App")

uploaded_file = st.file_uploader("Tải ảnh của bạn lên", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Đọc ảnh
    image = Image.open(uploaded_file).convert('L') # Chuyển sang ảnh xám
    image_np = np.array(image)

    # Cấu hình tham số HOG
    orientations = st.sidebar.slider("Orientations", 4, 12, 9)
    pixels_per_cell = st.sidebar.slider("Pixels per cell", 4, 16, 8)

    # Áp dụng thuật toán HOG
    fd, hog_image = hog(
        image_np,
        orientations=orientations,
        pixels_per_cell=(pixels_per_cell, pixels_per_cell),
        cells_per_block=(2, 2),
        visualize=True
    )

    # Tối ưu tương phản để hiển thị rõ HOG
    hog_image_rescaled = exposure.rescale_intensity(hog_image, in_range=(0, 10))

    # Hiển thị kết quả
    col1, col2 = st.columns(2)
    with col1:
        st.image(image, caption="Ảnh gốc (Gray)", use_container_width=True)
    with col2:
        st.image(hog_image_rescaled, caption="Kết quả thuật toán HOG", use_container_width=True)
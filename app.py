
import streamlit as st
import numpy as np
import cv2
import io
import matplotlib.pyplot as plt

from PIL import Image, ImageEnhance, ImageOps

# Existing basic image-processing functions
from image_processing import (
    grayscale,
    blur,
    edge_detection,
    sharpening,
    brightness,
    contrast,
    rotation,
    resizing,
    inversion
)


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="PragyanAI Advanced Image Processing Studio",
    page_icon="🖼️",
    layout="wide"
)

st.title("🖼️ PragyanAI Advanced Image Processing Studio")

st.markdown("""
**Advanced Digital Image Processing & Computer Vision Lab**

Upload images, experiment with algorithms, compare results,
analyze pixels and download processed images.
""")

st.divider()


# ============================================================
# 2. HELPER FUNCTIONS
# ============================================================

def pil_to_cv(image):
    """Convert PIL RGB image to OpenCV BGR image."""
    return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)


def cv_to_pil(image):
    """Convert OpenCV BGR or grayscale image to PIL RGB."""
    if len(image.shape) == 2:
        return Image.fromarray(image).convert("RGB")

    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def get_image_bytes(image, image_format="PNG"):
    """Convert PIL image into downloadable bytes."""
    buffer = io.BytesIO()
    image.save(buffer, format=image_format)
    return buffer.getvalue()


def show_histogram(image):
    """Display RGB intensity histograms."""
    img_array = np.array(image.convert("RGB"))

    fig, ax = plt.subplots(figsize=(10, 4))

    for i, channel in enumerate(["Red", "Green", "Blue"]):
        histogram = np.histogram(
            img_array[:, :, i],
            bins=256,
            range=(0, 256)
        )[0]

        ax.plot(histogram, label=channel)

    ax.set_title("RGB Histogram")
    ax.set_xlabel("Pixel Intensity")
    ax.set_ylabel("Pixel Count")
    ax.legend()
    ax.grid(alpha=0.2)

    st.pyplot(fig)
    plt.close(fig)


def make_binary_mask(mask_image, target_size):
    """Convert uploaded mask into a binary mask."""
    mask = mask_image.convert("L").resize(target_size)
    mask_array = np.array(mask)

    return np.where(mask_array > 127, 255, 0).astype(np.uint8)


# ============================================================
# 3. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("⚙️ Processing Lab")

category = st.sidebar.selectbox(
    "Select Category",
    [
        "Basic Image Editing",
        "Image Enhancement",
        "Image Segmentation",
        "Watermark Tools",
        "Image Blending & Merging",
        "Morphological Processing",
        "Geometric Transformations",
        "Image Analysis",
        "Computer Vision"
    ]
)


# ============================================================
# 4. IMAGE UPLOAD
# ============================================================

st.sidebar.subheader("Image Upload")

uploaded_file = st.sidebar.file_uploader(
    "Upload Main Image",
    type=["jpg", "jpeg", "png", "bmp", "webp", "tiff"]
)

if uploaded_file is None:
    st.info("Upload an image from the sidebar to begin.")

    st.markdown("""
    ### Available capabilities

    - Basic editing and image enhancement
    - Histogram equalization and CLAHE
    - Image segmentation and thresholding
    - Watermark addition and authorized restoration
    - Image blending, overlay and merging
    - Morphological operations
    - Geometric transformations
    - Histogram and image analysis
    - Contour, shape and QR code detection
    """)

    st.stop()


try:
    original_image = Image.open(uploaded_file).convert("RGB")
except Exception as e:
    st.error(f"Unable to open image: {e}")
    st.stop()


# ============================================================
# 5. ORIGINAL IMAGE INFORMATION
# ============================================================

with st.sidebar.expander("Image Information"):
    st.write("Width:", original_image.width, "pixels")
    st.write("Height:", original_image.height, "pixels")
    st.write("Format:", uploaded_file.type)
    st.write("Mode:", original_image.mode)


# ============================================================
# 6. PROCESSING OPTIONS
# ============================================================

processed_image = original_image.copy()
operation = ""
extra_result = None
extra_label = None


# ============================================================
# CATEGORY 1: BASIC IMAGE EDITING
# ============================================================

if category == "Basic Image Editing":

    st.header("Basic Image Editing")

    operation = st.selectbox(
        "Choose Operation",
        [
            "Original",
            "Grayscale",
            "Gaussian Blur",
            "Edge Detection",
            "Sharpening",
            "Brightness",
            "Contrast",
            "Rotation",
            "Resizing",
            "Inversion",
            "Horizontal Flip",
            "Vertical Flip",
            "Crop"
        ]
    )

    if operation == "Original":
        processed_image = original_image.copy()

    elif operation == "Grayscale":
        processed_image = grayscale(original_image)

    elif operation == "Gaussian Blur":
        amount = st.slider("Blur Radius", 1, 30, 5)
        processed_image = blur(original_image, amount)

    elif operation == "Edge Detection":
        processed_image = edge_detection(original_image)

    elif operation == "Sharpening":
        amount = st.slider("Sharpness", 0.0, 5.0, 2.0, 0.1)
        processed_image = sharpening(original_image, amount)

    elif operation == "Brightness":
        amount = st.slider("Brightness", 0.0, 3.0, 1.5, 0.1)
        processed_image = brightness(original_image, amount)

    elif operation == "Contrast":
        amount = st.slider("Contrast", 0.0, 3.0, 1.5, 0.1)
        processed_image = contrast(original_image, amount)

    elif operation == "Rotation":
        angle = st.slider("Rotation Angle", 0, 360, 90)
        processed_image = rotation(original_image, angle)

    elif operation == "Resizing":
        col1, col2 = st.columns(2)
        width = col1.number_input(
            "Width", min_value=1, max_value=5000, value=500
        )
        height = col2.number_input(
            "Height", min_value=1, max_value=5000, value=500
        )
        processed_image = resizing(
            original_image, int(width), int(height)
        )

    elif operation == "Inversion":
        processed_image = inversion(original_image)

    elif operation == "Horizontal Flip":
        processed_image = ImageOps.mirror(original_image)

    elif operation == "Vertical Flip":
        processed_image = ImageOps.flip(original_image)

    elif operation == "Crop":
        col1, col2 = st.columns(2)
        left = col1.slider("Left", 0, original_image.width - 1, 0)
        top = col2.slider("Top", 0, original_image.height - 1, 0)

        right = st.slider(
            "Right",
            left + 1,
            original_image.width,
            original_image.width
        )

        bottom = st.slider(
            "Bottom",
            top + 1,
            original_image.height,
            original_image.height
        )

        processed_image = original_image.crop(
            (left, top, right, bottom)
        )


# ============================================================
# CATEGORY 2: IMAGE ENHANCEMENT
# ============================================================

elif category == "Image Enhancement":

    st.header("Advanced Image Enhancement")

    operation = st.selectbox(
        "Choose Enhancement",
        [
            "Histogram Equalization",
            "CLAHE",
            "Gamma Correction",
            "Gaussian Denoising",
            "Median Denoising",
            "Bilateral Filtering",
            "Auto Contrast",
            "Color Enhancement",
            "White Balance",
            "Unsharp Masking",
            "RGB Channel Separation"
        ]
    )

    cv_image = pil_to_cv(original_image)

    if operation == "Histogram Equalization":

        gray = cv2.cvtColor(
            cv_image, cv2.COLOR_BGR2GRAY
        )

        result = cv2.equalizeHist(gray)
        processed_image = cv_to_pil(result)

    elif operation == "CLAHE":

        clip = st.slider("Clip Limit", 1.0, 10.0, 2.0)
        grid = st.slider("Grid Size", 2, 16, 8)

        lab = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
        l, a, b = cv2.split(lab)

        clahe = cv2.createCLAHE(
            clipLimit=clip,
            tileGridSize=(grid, grid)
        )

        enhanced_l = clahe.apply(l)

        result = cv2.merge((enhanced_l, a, b))
        result = cv2.cvtColor(
            result, cv2.COLOR_LAB2BGR
        )

        processed_image = cv_to_pil(result)

    elif operation == "Gamma Correction":

        gamma = st.slider("Gamma Value", 0.1, 5.0, 1.5, 0.1)

        lookup = np.array([
            ((i / 255.0) ** (1.0 / gamma)) * 255
            for i in range(256)
        ]).astype("uint8")

        result = cv2.LUT(cv_image, lookup)
        processed_image = cv_to_pil(result)

    elif operation == "Gaussian Denoising":

        strength = st.slider("Denoising Strength", 1, 30, 10)

        result = cv2.GaussianBlur(
            cv_image, (5, 5), strength
        )

        processed_image = cv_to_pil(result)

    elif operation == "Median Denoising":

        kernel = st.select_slider(
            "Kernel Size",
            options=[3, 5, 7, 9, 11],
            value=5
        )

        result = cv2.medianBlur(cv_image, kernel)
        processed_image = cv_to_pil(result)

    elif operation == "Bilateral Filtering":

        diameter = st.slider("Filter Diameter", 3, 15, 9)
        sigma = st.slider("Sigma", 10, 150, 75)

        result = cv2.bilateralFilter(
            cv_image, diameter, sigma, sigma
        )

        processed_image = cv_to_pil(result)

    elif operation == "Auto Contrast":

        processed_image = ImageOps.autocontrast(
            original_image
        )

    elif operation == "Color Enhancement":

        amount = st.slider("Color Enhancement", 0.0, 3.0, 1.5)
        processed_image = ImageEnhance.Color(
            original_image
        ).enhance(amount)

    elif operation == "White Balance":

        lab = cv2.cvtColor(cv_image, cv2.COLOR_BGR2LAB)
        avg_a = np.mean(lab[:, :, 1])
        avg_b = np.mean(lab[:, :, 2])

        lab[:, :, 1] = np.clip(
            lab[:, :, 1].astype(float) - ((avg_a - 128) * 0.5),
            0, 255
        ).astype(np.uint8)

        lab[:, :, 2] = np.clip(
            lab[:, :, 2].astype(float) - ((avg_b - 128) * 0.5),
            0, 255
        ).astype(np.uint8)

        result = cv2.cvtColor(
            lab, cv2.COLOR_LAB2BGR
        )

        processed_image = cv_to_pil(result)

    elif operation == "Unsharp Masking":

        amount = st.slider("Sharpen Amount", 0.1, 3.0, 1.0)
        sigma = st.slider("Blur Sigma", 0.5, 5.0, 1.0)

        blurred = cv2.GaussianBlur(
            cv_image, (0, 0), sigma
        )

        result = cv2.addWeighted(
            cv_image, 1 + amount,
            blurred, -amount,
            0
        )

        processed_image = cv_to_pil(result)

    elif operation == "RGB Channel Separation":

        channel = st.selectbox(
            "Select Channel",
            ["Red", "Green", "Blue"]
        )

        rgb = np.array(original_image)

        channel_index = {
            "Red": 0,
            "Green": 1,
            "Blue": 2
        }[channel]

        isolated = np.zeros_like(rgb)
        isolated[:, :, channel_index] = rgb[:, :, channel_index]

        processed_image = Image.fromarray(isolated)


# ============================================================
# CATEGORY 3: IMAGE SEGMENTATION
# ============================================================

elif category == "Image Segmentation":

    st.header("Image Segmentation & Thresholding")

    operation = st.selectbox(
        "Choose Segmentation Technique",
        [
            "Binary Thresholding",
            "Adaptive Thresholding",
            "Otsu Thresholding",
            "K-Means Segmentation",
            "Color Segmentation"
        ]
    )

    cv_image = pil_to_cv(original_image)
    gray = cv2.cvtColor(
        cv_image, cv2.COLOR_BGR2GRAY
    )

    if operation == "Binary Thresholding":

        threshold = st.slider("Threshold", 0, 255, 127)

        _, result = cv2.threshold(
            gray, threshold, 255, cv2.THRESH_BINARY
        )

        processed_image = cv_to_pil(result)

    elif operation == "Adaptive Thresholding":

        block_size = st.select_slider(
            "Block Size",
            options=[3, 5, 7, 9, 11, 15, 21, 31],
            value=11
        )

        constant = st.slider("Constant C", -20, 20, 2)

        result = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            constant
        )

        processed_image = cv_to_pil(result)

    elif operation == "Otsu Thresholding":

        _, result = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        processed_image = cv_to_pil(result)

    elif operation == "K-Means Segmentation":

        clusters = st.slider("Number of Clusters", 2, 10, 3)

        pixels = cv_image.reshape((-1, 3)).astype(np.float32)

        criteria = (
            cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER,
            100,
            0.2
        )

        _, labels, centers = cv2.kmeans(
            pixels,
            clusters,
            None,
            criteria,
            10,
            cv2.KMEANS_PP_CENTERS
        )

        centers = np.uint8(centers)
        segmented = centers[labels.flatten()]
        segmented = segmented.reshape(cv_image.shape)

        processed_image = cv_to_pil(segmented)

    elif operation == "Color Segmentation":

        st.write("Select an HSV color range.")

        h_min = st.slider("Hue Minimum", 0, 179, 0)
        h_max = st.slider("Hue Maximum", 0, 179, 20)
        s_min = st.slider("Saturation Minimum", 0, 255, 80)
        v_min = st.slider("Value Minimum", 0, 255, 50)

        hsv = cv2.cvtColor(
            cv_image, cv2.COLOR_BGR2HSV
        )

        lower = np.array([h_min, s_min, v_min])
        upper = np.array([h_max, 255, 255])

        mask = cv2.inRange(hsv, lower, upper)

        result = cv2.bitwise_and(
            cv_image, cv_image, mask=mask
        )

        processed_image = cv_to_pil(result)
        extra_result = cv_to_pil(mask)
        extra_label = "Color Mask"


# ============================================================
# CATEGORY 4: WATERMARK TOOLS
# ============================================================

elif category == "Watermark Tools":

    st.header("Watermark Management")

    operation = st.selectbox(
        "Choose Watermark Operation",
        [
            "Add Text Watermark",
            "Add Logo Watermark",
            "Remove Authorized Watermark Using Mask"
        ]
    )

    if operation == "Add Text Watermark":

        text = st.text_input(
            "Watermark Text",
            "PragyanAI"
        )

        opacity = st.slider("Opacity", 10, 100, 50)
        font_size = st.slider("Font Size", 15, 150, 50)

        position = st.selectbox(
            "Position",
            [
                "Top Left",
                "Top Right",
                "Center",
                "Bottom Left",
                "Bottom Right"
            ]
        )

        base = original_image.convert("RGBA")
        overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))

        from PIL import ImageDraw, ImageFont

        draw = ImageDraw.Draw(overlay)

        try:
            font = ImageFont.truetype(
                "DejaVuSans.ttf", font_size
            )
        except OSError:
            font = ImageFont.load_default()

        bbox = draw.textbbox((0, 0), text, font=font)
        text_width = bbox[2] - bbox[0]
        text_height = bbox[3] - bbox[1]

        margin = 20

        positions = {
            "Top Left": (margin, margin),
            "Top Right": (
                base.width - text_width - margin, margin
            ),
            "Center": (
                (base.width - text_width) // 2,
                (base.height - text_height) // 2
            ),
            "Bottom Left": (
                margin, base.height - text_height - margin
            ),
            "Bottom Right": (
                base.width - text_width - margin,
                base.height - text_height - margin
            )
        }

        x, y = positions[position]

        draw.text(
            (x, y),
            text,
            fill=(255, 255, 255, int(255 * opacity / 100)),
            font=font
        )

        result = Image.alpha_composite(base, overlay)
        processed_image = result.convert("RGB")

    elif operation == "Add Logo Watermark":

        logo_file = st.file_uploader(
            "Upload Logo",
            type=["png", "jpg", "jpeg"],
            key="logo_upload"
        )

        opacity = st.slider("Logo Opacity", 10, 100, 60)
        logo_width = st.slider("Logo Width", 30, 500, 150)

        if logo_file:

            logo = Image.open(logo_file).convert("RGBA")

            ratio = logo_width / logo.width
            logo_height = max(1, int(logo.height * ratio))

            logo = logo.resize(
                (logo_width, logo_height)
            )

            alpha = logo.getchannel("A").point(
                lambda p: int(p * opacity / 100)
            )

            logo.putalpha(alpha)

            base = original_image.convert("RGBA")

            position = (
                max(0, base.width - logo.width - 20),
                max(0, base.height - logo.height - 20)
            )

            base.alpha_composite(logo, position)

            processed_image = base.convert("RGB")

        else:
            st.info("Upload a logo to apply it as a watermark.")

    elif operation == "Remove Authorized Watermark Using Mask":

        st.warning(
            "Use this restoration feature only on images you own "
            "or are authorized to edit. Do not remove copyright "
            "or ownership marks from others' protected images."
        )

        mask_file = st.file_uploader(
            "Upload a black-and-white mask image",
            type=["png", "jpg", "jpeg"],
            key="mask_upload"
        )

        if mask_file:

            mask_image = Image.open(mask_file)

            mask = make_binary_mask(
                mask_image,
                original_image.size
            )

            cv_image = pil_to_cv(original_image)

            radius = st.slider(
                "Inpainting Radius",
                1, 15, 5
            )

            result = cv2.inpaint(
                cv_image,
                mask,
                radius,
                cv2.INPAINT_TELEA
            )

            processed_image = cv_to_pil(result)

        else:
            st.info(
                "Upload a mask where white marks the area "
                "to restore and black protects the remaining image."
            )


# ============================================================
# CATEGORY 5: IMAGE BLENDING AND MERGING
# ============================================================

elif category == "Image Blending & Merging":

    st.header("Image Blending & Merging")

    operation = st.selectbox(
        "Choose Operation",
        [
            "Alpha Blending",
            "Weighted Image Blending",
            "Side-by-Side Merge",
            "Vertical Merge",
            "Image Overlay"
        ]
    )

    second_file = st.file_uploader(
        "Upload Second Image",
        type=["jpg", "jpeg", "png", "bmp", "webp"],
        key="second_image"
    )

    if second_file:

        second_image = Image.open(
            second_file
        ).convert("RGB")

        if operation == "Alpha Blending":

            alpha = st.slider(
                "Blending Ratio",
                0.0, 1.0, 0.5, 0.05
            )

            second_resized = second_image.resize(
                original_image.size
            )

            processed_image = Image.blend(
                original_image,
                second_resized,
                alpha
            )

        elif operation == "Weighted Image Blending":

            alpha = st.slider(
                "First Image Weight",
                0.0, 1.0, 0.5, 0.05
            )

            beta = 1.0 - alpha

            first_cv = pil_to_cv(original_image)
            second_cv = pil_to_cv(
                second_image.resize(original_image.size)
            )

            result = cv2.addWeighted(
                first_cv, alpha,
                second_cv, beta,
                0
            )

            processed_image = cv_to_pil(result)

        elif operation == "Side-by-Side Merge":

            height = max(
                original_image.height,
                second_image.height
            )

            first = original_image.resize(
                (
                    int(original_image.width * height / original_image.height),
                    height
                )
            )

            second = second_image.resize(
                (
                    int(second_image.width * height / second_image.height),
                    height
                )
            )

            canvas = Image.new(
                "RGB",
                (first.width + second.width, height),
                "white"
            )

            canvas.paste(first, (0, 0))
            canvas.paste(second, (first.width, 0))

            processed_image = canvas

        elif operation == "Vertical Merge":

            width = max(
                original_image.width,
                second_image.width
            )

            first = original_image.resize(
                (
                    width,
                    int(original_image.height * width / original_image.width)
                )
            )

            second = second_image.resize(
                (
                    width,
                    int(second_image.height * width / second_image.width)
                )
            )

            canvas = Image.new(
                "RGB",
                (width, first.height + second.height),
                "white"
            )

            canvas.paste(first, (0, 0))
            canvas.paste(second, (0, first.height))

            processed_image = canvas

        elif operation == "Image Overlay":

            opacity = st.slider(
                "Overlay Opacity",
                0.0, 1.0, 0.5, 0.05
            )

            second_resized = second_image.resize(
                original_image.size
            )

            processed_image = Image.blend(
                original_image,
                second_resized,
                opacity
            )

    else:
        st.info("Upload a second image to use blending and merging.")


# ============================================================
# CATEGORY 6: MORPHOLOGICAL PROCESSING
# ============================================================

elif category == "Morphological Processing":

    st.header("Morphological Image Processing")

    operation = st.selectbox(
        "Choose Morphological Operation",
        [
            "Erosion",
            "Dilation",
            "Opening",
            "Closing",
            "Morphological Gradient",
            "Top Hat",
            "Black Hat"
        ]
    )

    kernel_size = st.select_slider(
        "Kernel Size",
        options=[3, 5, 7, 9, 11],
        value=5
    )

    iterations = st.slider(
        "Iterations",
        1, 10, 1
    )

    gray = cv2.cvtColor(
        pil_to_cv(original_image),
        cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY
    )

    kernel = np.ones(
        (kernel_size, kernel_size),
        np.uint8
    )

    operations = {
        "Erosion": cv2.MORPH_ERODE,
        "Dilation": cv2.MORPH_DILATE,
        "Opening": cv2.MORPH_OPEN,
        "Closing": cv2.MORPH_CLOSE,
        "Morphological Gradient": cv2.MORPH_GRADIENT,
        "Top Hat": cv2.MORPH_TOPHAT,
        "Black Hat": cv2.MORPH_BLACKHAT
    }

    result = cv2.morphologyEx(
        binary,
        operations[operation],
        kernel,
        iterations=iterations
    )

    processed_image = cv_to_pil(result)


# ============================================================
# CATEGORY 7: GEOMETRIC TRANSFORMATIONS
# ============================================================

elif category == "Geometric Transformations":

    st.header("Geometric Transformations")

    operation = st.selectbox(
        "Choose Transformation",
        [
            "Translation",
            "Scaling",
            "Shearing",
            "Perspective Transformation",
            "Horizontal Flip",
            "Vertical Flip"
        ]
    )

    cv_image = pil_to_cv(original_image)
    height, width = cv_image.shape[:2]

    if operation == "Translation":

        x_shift = st.slider(
            "Horizontal Shift",
            -500, 500, 50
        )

        y_shift = st.slider(
            "Vertical Shift",
            -500, 500, 50
        )

        matrix = np.float32([
            [1, 0, x_shift],
            [0, 1, y_shift]
        ])

        result = cv2.warpAffine(
            cv_image,
            matrix,
            (width, height)
        )

        processed_image = cv_to_pil(result)

    elif operation == "Scaling":

        scale = st.slider(
            "Scale Factor",
            0.1, 3.0, 1.5, 0.1
        )

        result = cv2.resize(
            cv_image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_LINEAR
        )

        processed_image = cv_to_pil(result)

    elif operation == "Shearing":

        shear = st.slider(
            "Shear Factor",
            -1.0, 1.0, 0.3, 0.05
        )

        matrix = np.float32([
            [1, shear, 0],
            [0, 1, 0]
        ])

        result = cv2.warpAffine(
            cv_image,
            matrix,
            (width, height)
        )

        processed_image = cv_to_pil(result)

    elif operation == "Perspective Transformation":

        st.info(
            "Applies a perspective transformation using "
            "a default four-corner mapping."
        )

        source = np.float32([
            [0, 0],
            [width - 1, 0],
            [0, height - 1],
            [width - 1, height - 1]
        ])

        destination = np.float32([
            [width * 0.1, height * 0.1],
            [width * 0.9, 0],
            [0, height * 0.9],
            [width - 1, height - 1]
        ])

        matrix = cv2.getPerspectiveTransform(
            source, destination
        )

        result = cv2.warpPerspective(
            cv_image,
            matrix,
            (width, height)
        )

        processed_image = cv_to_pil(result)

    elif operation == "Horizontal Flip":

        processed_image = cv_to_pil(
            cv2.flip(cv_image, 1)
        )

    elif operation == "Vertical Flip":

        processed_image = cv_to_pil(
            cv2.flip(cv_image, 0)
        )


# ============================================================
# CATEGORY 8: IMAGE ANALYSIS
# ============================================================

elif category == "Image Analysis":

    st.header("Image Analysis & Statistics")

    operation = st.selectbox(
        "Choose Analysis",
        [
            "RGB Histogram",
            "Grayscale Histogram",
            "Image Statistics",
            "Color Channel Analysis",
            "Image Difference"
        ]
    )

    if operation == "RGB Histogram":

        show_histogram(original_image)
        processed_image = original_image.copy()

    elif operation == "Grayscale Histogram":

        gray = cv2.cvtColor(
            pil_to_cv(original_image),
            cv2.COLOR_BGR2GRAY
        )

        fig, ax = plt.subplots(figsize=(10, 4))

        ax.hist(
            gray.ravel(),
            bins=256,
            range=(0, 256)
        )

        ax.set_title("Grayscale Histogram")
        ax.set_xlabel("Pixel Intensity")
        ax.set_ylabel("Pixel Count")

        st.pyplot(fig)
        plt.close(fig)

        processed_image = original_image.copy()

    elif operation == "Image Statistics":

        pixels = np.array(original_image)

        st.write("Image dimensions:", original_image.size)
        st.write("Total pixels:", original_image.width * original_image.height)
        st.write("Mean RGB:", pixels.mean(axis=(0, 1)).round(2))
        st.write("Minimum pixel value:", pixels.min())
        st.write("Maximum pixel value:", pixels.max())
        st.write("Standard deviation:", round(float(pixels.std()), 2))

        processed_image = original_image.copy()

    elif operation == "Color Channel Analysis":

        rgb = np.array(original_image)

        channel_names = ["Red", "Green", "Blue"]

        cols = st.columns(3)

        for i, name in enumerate(channel_names):

            channel = np.zeros_like(rgb)
            channel[:, :, i] = rgb[:, :, i]

            with cols[i]:
                st.write(name)
                st.image(channel, use_container_width=True)

        processed_image = original_image.copy()

    elif operation == "Image Difference":

        comparison_file = st.file_uploader(
            "Upload comparison image",
            type=["jpg", "jpeg", "png"],
            key="comparison_image"
        )

        if comparison_file:

            second = Image.open(
                comparison_file
            ).convert("RGB").resize(
                original_image.size
            )

            first_array = np.array(original_image).astype(np.int16)
            second_array = np.array(second).astype(np.int16)

            difference = np.abs(
                first_array - second_array
            ).astype(np.uint8)

            processed_image = Image.fromarray(difference)


# ============================================================
# CATEGORY 9: COMPUTER VISION
# ============================================================

elif category == "Computer Vision":

    st.header("Computer Vision Utilities")

    operation = st.selectbox(
        "Choose Computer Vision Tool",
        [
            "Contour Detection",
            "Shape Detection",
            "QR Code Detection",
            "Canny Edge Detection"
        ]
    )

    cv_image = pil_to_cv(original_image)
    gray = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2GRAY
    )

    if operation == "Contour Detection":

        threshold = st.slider(
            "Contour Threshold",
            0, 255, 127
        )

        _, binary = cv2.threshold(
            gray,
            threshold,
            255,
            cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = cv_image.copy()

        cv2.drawContours(
            result,
            contours,
            -1,
            (0, 255, 0),
            2
        )

        st.write("Number of contours:", len(contours))

        processed_image = cv_to_pil(result)

    elif operation == "Shape Detection":

        _, binary = cv2.threshold(
            gray,
            127,
            255,
            cv2.THRESH_BINARY
        )

        contours, _ = cv2.findContours(
            binary,
            cv2.RETR_EXTERNAL,
            cv2.CHAIN_APPROX_SIMPLE
        )

        result = cv_image.copy()
        shape_counts = {}

        for contour in contours:

            area = cv2.contourArea(contour)

            if area < 100:
                continue

            perimeter = cv2.arcLength(
                contour, True
            )

            approximation = cv2.approxPolyDP(
                contour,
                0.04 * perimeter,
                True
            )

            vertices = len(approximation)

            if vertices == 3:
                shape = "Triangle"
            elif vertices == 4:
                shape = "Quadrilateral"
            elif vertices == 5:
                shape = "Pentagon"
            elif vertices > 5:
                shape = "Circle / Other"
            else:
                shape = "Unknown"

            shape_counts[shape] = (
                shape_counts.get(shape, 0) + 1
            )

            x, y, w, h = cv2.boundingRect(contour)

            cv2.rectangle(
                result,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

            cv2.putText(
                result,
                shape,
                (x, max(15, y - 5)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 0, 255),
                1
            )

        st.write("Detected shapes:", shape_counts)

        processed_image = cv_to_pil(result)

    elif operation == "QR Code Detection":

        detector = cv2.QRCodeDetector()

        result, points, _ = detector.detectAndDecode(
            cv_image
        )

        output = cv_image.copy()

        if points is not None:

            points = points.astype(int).reshape(-1, 2)

            cv2.polylines(
                output,
                [points],
                True,
                (0, 255, 0),
                3
            )

            st.success("QR Code detected.")

            if result:
                st.write("Decoded content:")
                st.code(result)

        else:
            st.warning("No QR code detected.")

        processed_image = cv_to_pil(output)

    elif operation == "Canny Edge Detection":

        low = st.slider("Lower Threshold", 0, 255, 50)
        high = st.slider("Upper Threshold", 0, 255, 150)

        result = cv2.Canny(gray, low, high)

        processed_image = cv_to_pil(result)


# ============================================================
# 7. ORIGINAL AND PROCESSED IMAGE PREVIEW
# ============================================================

st.divider()

st.subheader("Image Processing Preview")

col1, col2 = st.columns(2)

with col1:
    st.markdown("#### Original Image")
    st.image(
        original_image,
        use_container_width=True
    )

with col2:
    st.markdown("#### Processed Image")
    st.image(
        processed_image,
        use_container_width=True
    )


# ============================================================
# 8. ADDITIONAL OUTPUT
# ============================================================

if extra_result is not None:

    st.subheader(extra_label)
    st.image(
        extra_result,
        use_container_width=True
    )


# ============================================================
# 9. IMAGE INFORMATION
# ============================================================

st.divider()

st.subheader("📊 Processing Information")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Original Width",
    f"{original_image.width} px"
)

col2.metric(
    "Original Height",
    f"{original_image.height} px"
)

col3.metric(
    "Processed Width",
    f"{processed_image.width} px"
)

col4.metric(
    "Processed Height",
    f"{processed_image.height} px"
)

st.write("Selected Category:", category)
st.write("Selected Operation:", operation)


# ============================================================
# 10. DOWNLOAD PROCESSED IMAGE
# ============================================================

st.divider()

st.subheader("⬇️ Download Processed Image")

download_format = st.selectbox(
    "Select Download Format",
    ["PNG", "JPEG", "WEBP"]
)

download_image = processed_image.convert("RGB")

download_data = get_image_bytes(
    download_image,
    download_format
)

st.download_button(
    label=f"Download Processed Image ({download_format})",
    data=download_data,
    file_name=f"pragyanai_processed_image.{download_format.lower()}",
    mime={
        "PNG": "image/png",
        "JPEG": "image/jpeg",
        "WEBP": "image/webp"
    }[download_format],
    use_container_width=True
)


# ============================================================
# 11. FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="text-align:center;">
        <h4>PragyanAI</h4>
        <p>Advanced Image Processing & Computer Vision Lab</p>
        <p>Learn • Experiment • Build • Deploy</p>
    </div>
    """,
    unsafe_allow_html=True
)

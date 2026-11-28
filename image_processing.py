
import cv2
import numpy as np
import io

from PIL import (
    Image,
    ImageFilter,
    ImageEnhance,
    ImageOps,
    ImageDraw,
    ImageFont
)


# ============================================================
# 1. IMAGE CONVERSION UTILITIES
# ============================================================

def pil_to_cv(image):
    """Convert PIL image to OpenCV BGR format."""
    return cv2.cvtColor(
        np.array(image.convert("RGB")),
        cv2.COLOR_RGB2BGR
    )


def cv_to_pil(image):
    """Convert OpenCV image to PIL RGB format."""
    if len(image.shape) == 2:
        return Image.fromarray(image).convert("RGB")

    return Image.fromarray(
        cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    )


# ============================================================
# 2. BASIC IMAGE PROCESSING
# ============================================================

def grayscale(image):
    """Convert image to grayscale."""
    return ImageOps.grayscale(image).convert("RGB")


def blur(image, intensity=5):
    """Apply Gaussian blur."""
    return image.filter(
        ImageFilter.GaussianBlur(radius=intensity)
    )


def edge_detection(image):
    """Detect image edges."""
    return image.filter(
        ImageFilter.FIND_EDGES
    )


def sharpening(image, intensity=2.0):
    """Enhance image sharpness."""
    enhancer = ImageEnhance.Sharpness(image)
    return enhancer.enhance(intensity)


def brightness(image, intensity=1.5):
    """Adjust image brightness."""
    enhancer = ImageEnhance.Brightness(image)
    return enhancer.enhance(intensity)


def contrast(image, intensity=1.5):
    """Adjust image contrast."""
    enhancer = ImageEnhance.Contrast(image)
    return enhancer.enhance(intensity)


def rotation(image, angle=90):
    """Rotate image by specified angle."""
    return image.rotate(
        angle,
        expand=True
    )


def resizing(image, width=500, height=500):
    """Resize image."""
    return image.resize(
        (int(width), int(height)),
        Image.Resampling.LANCZOS
    )


def inversion(image):
    """Invert image colours."""
    return ImageOps.invert(
        image.convert("RGB")
    )


# ============================================================
# 3. ADVANCED IMAGE ENHANCEMENT
# ============================================================

def histogram_equalization(image):
    """Apply grayscale histogram equalization."""
    cv_image = pil_to_cv(image)

    gray = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2GRAY
    )

    result = cv2.equalizeHist(gray)

    return cv_to_pil(result)


def clahe(image, clip_limit=2.0, grid_size=8):
    """Apply Contrast Limited Adaptive Histogram Equalization."""
    cv_image = pil_to_cv(image)

    lab = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2LAB
    )

    l, a, b = cv2.split(lab)

    clahe_filter = cv2.createCLAHE(
        clipLimit=clip_limit,
        tileGridSize=(grid_size, grid_size)
    )

    enhanced_l = clahe_filter.apply(l)

    result = cv2.merge(
        (enhanced_l, a, b)
    )

    result = cv2.cvtColor(
        result,
        cv2.COLOR_LAB2BGR
    )

    return cv_to_pil(result)


def gamma_correction(image, gamma=1.5):
    """Apply gamma correction."""
    if gamma <= 0:
        raise ValueError("Gamma must be greater than zero.")

    cv_image = pil_to_cv(image)

    lookup_table = np.array([
        ((i / 255.0) ** (1.0 / gamma)) * 255
        for i in range(256)
    ]).clip(0, 255).astype(np.uint8)

    result = cv2.LUT(
        cv_image,
        lookup_table
    )

    return cv_to_pil(result)


def gaussian_denoising(image, kernel_size=5):
    """Reduce image noise using Gaussian blur."""
    cv_image = pil_to_cv(image)

    kernel_size = max(1, int(kernel_size))

    if kernel_size % 2 == 0:
        kernel_size += 1

    result = cv2.GaussianBlur(
        cv_image,
        (kernel_size, kernel_size),
        0
    )

    return cv_to_pil(result)


def median_denoising(image, kernel_size=5):
    """Reduce salt-and-pepper noise."""
    cv_image = pil_to_cv(image)

    kernel_size = max(3, int(kernel_size))

    if kernel_size % 2 == 0:
        kernel_size += 1

    result = cv2.medianBlur(
        cv_image,
        kernel_size
    )

    return cv_to_pil(result)


def bilateral_denoising(image, diameter=9, sigma=75):
    """Denoise while preserving edges."""
    cv_image = pil_to_cv(image)

    result = cv2.bilateralFilter(
        cv_image,
        diameter,
        sigma,
        sigma
    )

    return cv_to_pil(result)


def auto_contrast(image):
    """Automatically improve contrast."""
    return ImageOps.autocontrast(image)


def color_enhancement(image, intensity=1.5):
    """Adjust colour saturation."""
    enhancer = ImageEnhance.Color(image)
    return enhancer.enhance(intensity)


def white_balance(image):
    """Perform basic LAB-based white balance."""
    cv_image = pil_to_cv(image)

    lab = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2LAB
    )

    avg_a = np.mean(lab[:, :, 1])
    avg_b = np.mean(lab[:, :, 2])

    lab[:, :, 1] = np.clip(
        lab[:, :, 1].astype(np.float32)
        - ((avg_a - 128) * 0.5),
        0,
        255
    ).astype(np.uint8)

    lab[:, :, 2] = np.clip(
        lab[:, :, 2].astype(np.float32)
        - ((avg_b - 128) * 0.5),
        0,
        255
    ).astype(np.uint8)

    result = cv2.cvtColor(
        lab,
        cv2.COLOR_LAB2BGR
    )

    return cv_to_pil(result)


def unsharp_mask(image, amount=1.0, sigma=1.0):
    """Sharpen image using unsharp masking."""
    cv_image = pil_to_cv(image)

    blurred = cv2.GaussianBlur(
        cv_image,
        (0, 0),
        sigma
    )

    result = cv2.addWeighted(
        cv_image,
        1 + amount,
        blurred,
        -amount,
        0
    )

    return cv_to_pil(result)


def rgb_channel(image, channel="Red"):
    """Extract individual RGB colour channel."""
    rgb = np.array(image.convert("RGB"))

    channels = {
        "Red": 0,
        "Green": 1,
        "Blue": 2
    }

    if channel not in channels:
        raise ValueError("Invalid RGB channel.")

    result = np.zeros_like(rgb)

    index = channels[channel]

    result[:, :, index] = rgb[:, :, index]

    return Image.fromarray(result)


# ============================================================
# 4. IMAGE SEGMENTATION
# ============================================================

def binary_threshold(image, threshold=127):
    """Perform binary thresholding."""
    gray = cv2.cvtColor(
        pil_to_cv(image),
        cv2.COLOR_BGR2GRAY
    )

    _, result = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    return cv_to_pil(result)


def adaptive_threshold(image, block_size=11, constant=2):
    """Perform adaptive thresholding."""
    if block_size < 3 or block_size % 2 == 0:
        raise ValueError("Block size must be odd and at least 3.")

    gray = cv2.cvtColor(
        pil_to_cv(image),
        cv2.COLOR_BGR2GRAY
    )

    result = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        block_size,
        constant
    )

    return cv_to_pil(result)


def otsu_threshold(image):
    """Perform automatic Otsu thresholding."""
    gray = cv2.cvtColor(
        pil_to_cv(image),
        cv2.COLOR_BGR2GRAY
    )

    threshold, result = cv2.threshold(
        gray,
        0,
        255,
        cv2.THRESH_BINARY + cv2.THRESH_OTSU
    )

    return cv_to_pil(result), threshold


def kmeans_segmentation(image, clusters=3):
    """Segment image using K-Means clustering."""
    if clusters < 2:
        raise ValueError("Clusters must be at least 2.")

    cv_image = pil_to_cv(image)

    pixels = cv_image.reshape(
        (-1, 3)
    ).astype(np.float32)

    criteria = (
        cv2.TERM_CRITERIA_EPS
        + cv2.TERM_CRITERIA_MAX_ITER,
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

    segmented = centers[
        labels.flatten()
    ]

    segmented = segmented.reshape(
        cv_image.shape
    )

    return cv_to_pil(segmented)


def color_segmentation(
    image,
    lower_hsv=(0, 80, 50),
    upper_hsv=(20, 255, 255)
):
    """Segment image using HSV colour range."""
    cv_image = pil_to_cv(image)

    hsv = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2HSV
    )

    lower = np.array(
        lower_hsv,
        dtype=np.uint8
    )

    upper = np.array(
        upper_hsv,
        dtype=np.uint8
    )

    mask = cv2.inRange(
        hsv,
        lower,
        upper
    )

    result = cv2.bitwise_and(
        cv_image,
        cv_image,
        mask=mask
    )

    return cv_to_pil(result), cv_to_pil(mask)


# ============================================================
# 5. MORPHOLOGICAL PROCESSING
# ============================================================

def morphological_operation(
    image,
    operation="Erosion",
    kernel_size=5,
    iterations=1
):
    """Apply morphological operations."""
    gray = cv2.cvtColor(
        pil_to_cv(image),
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
        "Gradient": cv2.MORPH_GRADIENT,
        "Top Hat": cv2.MORPH_TOPHAT,
        "Black Hat": cv2.MORPH_BLACKHAT
    }

    if operation not in operations:
        raise ValueError("Unsupported morphological operation.")

    result = cv2.morphologyEx(
        binary,
        operations[operation],
        kernel,
        iterations=iterations
    )

    return cv_to_pil(result)


# ============================================================
# 6. GEOMETRIC TRANSFORMATIONS
# ============================================================

def horizontal_flip(image):
    """Flip image horizontally."""
    return ImageOps.mirror(image)


def vertical_flip(image):
    """Flip image vertically."""
    return ImageOps.flip(image)


def translation(image, x_shift=50, y_shift=50):
    """Translate image."""
    cv_image = pil_to_cv(image)

    height, width = cv_image.shape[:2]

    matrix = np.float32([
        [1, 0, x_shift],
        [0, 1, y_shift]
    ])

    result = cv2.warpAffine(
        cv_image,
        matrix,
        (width, height)
    )

    return cv_to_pil(result)


def scaling(image, scale=1.5):
    """Scale image."""
    if scale <= 0:
        raise ValueError("Scale must be positive.")

    cv_image = pil_to_cv(image)

    result = cv2.resize(
        cv_image,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_LINEAR
    )

    return cv_to_pil(result)


def shearing(image, shear=0.3):
    """Apply horizontal shear transformation."""
    cv_image = pil_to_cv(image)

    height, width = cv_image.shape[:2]

    matrix = np.float32([
        [1, shear, 0],
        [0, 1, 0]
    ])

    result = cv2.warpAffine(
        cv_image,
        matrix,
        (width, height)
    )

    return cv_to_pil(result)


def perspective_transform(image, destination_points=None):
    """Apply perspective transformation."""
    cv_image = pil_to_cv(image)

    height, width = cv_image.shape[:2]

    source_points = np.float32([
        [0, 0],
        [width - 1, 0],
        [0, height - 1],
        [width - 1, height - 1]
    ])

    if destination_points is None:
        destination_points = np.float32([
            [width * 0.1, height * 0.1],
            [width * 0.9, 0],
            [0, height * 0.9],
            [width - 1, height - 1]
        ])
    else:
        destination_points = np.float32(
            destination_points
        )

    if destination_points.shape != (4, 2):
        raise ValueError("Provide four destination points.")

    matrix = cv2.getPerspectiveTransform(
        source_points,
        destination_points
    )

    result = cv2.warpPerspective(
        cv_image,
        matrix,
        (width, height)
    )

    return cv_to_pil(result)


# ============================================================
# 7. WATERMARK UTILITIES
# ============================================================

def add_text_watermark(
    image,
    text="PragyanAI",
    opacity=50,
    font_size=50,
    position="Bottom Right",
    color=(255, 255, 255)
):
    """Add a transparent text watermark."""
    base = image.convert("RGBA")

    overlay = Image.new(
        "RGBA",
        base.size,
        (0, 0, 0, 0)
    )

    draw = ImageDraw.Draw(overlay)

    try:
        font = ImageFont.truetype(
            "DejaVuSans.ttf",
            font_size
        )
    except OSError:
        font = ImageFont.load_default()

    bbox = draw.textbbox(
        (0, 0),
        text,
        font=font
    )

    text_width = bbox[2] - bbox[0]
    text_height = bbox[3] - bbox[1]

    margin = 20

    positions = {
        "Top Left": (margin, margin),
        "Top Right": (
            base.width - text_width - margin,
            margin
        ),
        "Center": (
            (base.width - text_width) // 2,
            (base.height - text_height) // 2
        ),
        "Bottom Left": (
            margin,
            base.height - text_height - margin
        ),
        "Bottom Right": (
            base.width - text_width - margin,
            base.height - text_height - margin
        )
    }

    if position not in positions:
        raise ValueError("Invalid watermark position.")

    draw.text(
        positions[position],
        text,
        fill=(
            color[0],
            color[1],
            color[2],
            int(255 * opacity / 100)
        ),
        font=font
    )

    result = Image.alpha_composite(
        base,
        overlay
    )

    return result.convert("RGB")


def add_logo_watermark(
    image,
    logo,
    opacity=60,
    logo_width=150,
    position="Bottom Right"
):
    """Add a semi-transparent logo watermark."""
    base = image.convert("RGBA")
    logo = logo.convert("RGBA")

    logo_width = int(logo_width)

    if logo_width <= 0:
        raise ValueError("Logo width must be positive.")

    logo_height = max(
        1,
        int(logo.height * logo_width / logo.width)
    )

    logo = logo.resize(
        (logo_width, logo_height),
        Image.Resampling.LANCZOS
    )

    alpha = logo.getchannel("A").point(
        lambda p: int(p * opacity / 100)
    )

    logo.putalpha(alpha)

    positions = {
        "Top Left": (20, 20),
        "Top Right": (
            base.width - logo.width - 20,
            20
        ),
        "Center": (
            (base.width - logo.width) // 2,
            (base.height - logo.height) // 2
        ),
        "Bottom Left": (
            20,
            base.height - logo.height - 20
        ),
        "Bottom Right": (
            base.width - logo.width - 20,
            base.height - logo.height - 20
        )
    }

    if position not in positions:
        raise ValueError("Invalid watermark position.")

    x, y = positions[position]

    if x < 0 or y < 0:
        raise ValueError("Logo is too large for the image.")

    base.alpha_composite(
        logo,
        (x, y)
    )

    return base.convert("RGB")


def remove_authorized_mark_with_mask(
    image,
    mask,
    radius=5,
    method="TELEA"
):
    """
    Restore an authorized image area using inpainting.

    White mask pixels indicate areas to restore.
    Use only on images you own or have permission to edit.
    """
    cv_image = pil_to_cv(image)

    if isinstance(mask, Image.Image):
        mask = np.array(
            mask.convert("L").resize(image.size)
        )

    mask = np.asarray(mask)

    if mask.ndim == 3:
        mask = cv2.cvtColor(
            mask,
            cv2.COLOR_RGB2GRAY
        )

    mask = np.where(
        mask > 127,
        255,
        0
    ).astype(np.uint8)

    if mask.shape != cv_image.shape[:2]:
        raise ValueError("Mask dimensions do not match image.")

    inpaint_method = (
        cv2.INPAINT_TELEA
        if method.upper() == "TELEA"
        else cv2.INPAINT_NS
    )

    result = cv2.inpaint(
        cv_image,
        mask,
        radius,
        inpaint_method
    )

    return cv_to_pil(result)


# ============================================================
# 8. IMAGE BLENDING AND MERGING
# ============================================================

def alpha_blending(image1, image2, alpha=0.5):
    """Blend two images using alpha blending."""
    image1 = image1.convert("RGB")

    image2 = image2.convert("RGB").resize(
        image1.size
    )

    return Image.blend(
        image1,
        image2,
        alpha
    )


def weighted_blending(
    image1,
    image2,
    alpha=0.5,
    beta=None,
    gamma=0
):
    """Blend images using weighted addition."""
    if beta is None:
        beta = 1.0 - alpha

    first = pil_to_cv(image1)

    second = pil_to_cv(
        image2.resize(image1.size)
    )

    result = cv2.addWeighted(
        first,
        alpha,
        second,
        beta,
        gamma
    )

    return cv_to_pil(result)


def image_overlay(image1, image2, opacity=0.5):
    """Overlay second image on first image."""
    return alpha_blending(
        image1,
        image2,
        opacity
    )


def merge_horizontal(image1, image2):
    """Merge two images horizontally."""
    height = max(
        image1.height,
        image2.height
    )

    first = image1.resize((
        int(image1.width * height / image1.height),
        height
    ))

    second = image2.resize((
        int(image2.width * height / image2.height),
        height
    ))

    canvas = Image.new(
        "RGB",
        (first.width + second.width, height),
        "white"
    )

    canvas.paste(first, (0, 0))
    canvas.paste(second, (first.width, 0))

    return canvas


def merge_vertical(image1, image2):
    """Merge two images vertically."""
    width = max(
        image1.width,
        image2.width
    )

    first = image1.resize((
        width,
        int(image1.height * width / image1.width)
    ))

    second = image2.resize((
        width,
        int(image2.height * width / image2.width)
    ))

    canvas = Image.new(
        "RGB",
        (width, first.height + second.height),
        "white"
    )

    canvas.paste(first, (0, 0))
    canvas.paste(second, (0, first.height))

    return canvas


# ============================================================
# 9. COMPUTER VISION UTILITIES
# ============================================================

def canny_edge_detection(image, low=50, high=150):
    """Perform Canny edge detection."""
    gray = cv2.cvtColor(
        pil_to_cv(image),
        cv2.COLOR_BGR2GRAY
    )

    result = cv2.Canny(
        gray,
        low,
        high
    )

    return cv_to_pil(result)


def detect_contours(image, threshold=127):
    """Detect and draw image contours."""
    cv_image = pil_to_cv(image)

    gray = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2GRAY
    )

    _, binary = cv2.threshold(
        gray,
        threshold,
        255,
        cv2.THRESH_BINARY
    )

    contours, hierarchy = cv2.findContours(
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

    return cv_to_pil(result), contours


def detect_shapes(image, min_area=100):
    """Detect basic geometric shapes."""
    cv_image = pil_to_cv(image)

    gray = cv2.cvtColor(
        cv_image,
        cv2.COLOR_BGR2GRAY
    )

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

        if cv2.contourArea(contour) < min_area:
            continue

        perimeter = cv2.arcLength(
            contour,
            True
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

    return cv_to_pil(result), shape_counts


def detect_qr_code(image):
    """Detect and decode QR codes."""
    cv_image = pil_to_cv(image)

    detector = cv2.QRCodeDetector()

    decoded_text, points, _ = detector.detectAndDecode(
        cv_image
    )

    result = cv_image.copy()

    if points is not None:

        points = points.astype(int).reshape(-1, 2)

        cv2.polylines(
            result,
            [points],
            True,
            (0, 255, 0),
            3
        )

    return cv_to_pil(result), decoded_text


# ============================================================
# 10. IMAGE ANALYSIS
# ============================================================

def image_statistics(image):
    """Calculate image statistics."""
    pixels = np.array(
        image.convert("RGB")
    )

    return {
        "Width": image.width,
        "Height": image.height,
        "Total Pixels": image.width * image.height,
        "Mean RGB": pixels.mean(axis=(0, 1)),
        "Minimum Pixel": int(pixels.min()),
        "Maximum Pixel": int(pixels.max()),
        "Standard Deviation": float(pixels.std())
    }


def rgb_histogram(image):
    """Calculate RGB histograms."""
    pixels = np.array(
        image.convert("RGB")
    )

    histograms = {}

    for index, channel in enumerate(
        ["Red", "Green", "Blue"]
    ):

        histograms[channel] = np.histogram(
            pixels[:, :, index],
            bins=256,
            range=(0, 256)
        )[0]

    return histograms


def grayscale_histogram(image):
    """Calculate grayscale histogram."""
    gray = cv2.cvtColor(
        pil_to_cv(image),
        cv2.COLOR_BGR2GRAY
    )

    histogram = cv2.calcHist(
        [gray],
        [0],
        None,
        [256],
        [0, 256]
    )

    return histogram.flatten()


def image_difference(image1, image2):
    """Calculate absolute pixel difference."""
    image2 = image2.convert("RGB").resize(
        image1.size
    )

    first = np.array(
        image1.convert("RGB")
    ).astype(np.int16)

    second = np.array(
        image2
    ).astype(np.int16)

    difference = np.abs(
        first - second
    ).astype(np.uint8)

    return Image.fromarray(difference)


def image_similarity(image1, image2):
    """Calculate basic pixel similarity."""
    image2 = image2.convert("RGB").resize(
        image1.size
    )

    first = np.array(
        image1.convert("RGB")
    ).astype(np.float32)

    second = np.array(
        image2
    ).astype(np.float32)

    mae = np.mean(
        np.abs(first - second)
    )

    similarity = max(
        0.0,
        100.0 * (1.0 - mae / 255.0)
    )

    return {
        "Mean Absolute Error": float(mae),
        "Pixel Similarity (%)": float(similarity)
    }


# ============================================================
# 11. IMAGE EXPORT UTILITIES
# ============================================================

def convert_image_format(image, output_format="PNG"):
    """Convert image to PNG, JPEG or WEBP bytes."""
    output_format = output_format.upper()

    if output_format not in ["PNG", "JPEG", "WEBP"]:
        raise ValueError("Unsupported image format.")

    buffer = io.BytesIO()

    image.convert("RGB").save(
        buffer,
        format=output_format
    )

    return buffer.getvalue()


def get_image_dimensions(image):
    """Return image dimensions and aspect ratio."""
    return {
        "Width": image.width,
        "Height": image.height,
        "Aspect Ratio": round(
            image.width / image.height,
            3
        )
    }


# ============================================================
# END OF IMAGE PROCESSING MODULE
# No image uploads or test execution in this file.
# ============================================================


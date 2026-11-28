from PIL import Image
from image_processing import *

img = Image.open("sample.jpg").convert("RGB")

# Basic processing
display(grayscale(img))
display(blur(img, 5))

# Advanced enhancement
display(histogram_equalization(img))
display(clahe(img))
display(gamma_correction(img, 1.5))

# Segmentation
display(binary_threshold(img, 127))
display(kmeans_segmentation(img, 4))

# Watermark
display(add_text_watermark(img, "PragyanAI"))

# Image analysis
print(image_statistics(img))
print(image_similarity(img, img))

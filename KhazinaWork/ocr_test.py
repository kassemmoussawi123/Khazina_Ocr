from paddleocr import PaddleOCR, draw_ocr
from PIL import Image

IMAGE_PATH = "test_ar.jpg"

# Arabic OCR + angle classifier helps when the image is rotated
ocr = PaddleOCR(lang="ar", use_angle_cls=True)

result = ocr.ocr(IMAGE_PATH, cls=True)

# Print extracted text (box, text, confidence)
for line in result[0]:
    box = line[0]
    text, conf = line[1]
    print(f"{text}  (conf={conf:.3f})")

# Save visualization
image = Image.open(IMAGE_PATH).convert("RGB")
boxes = [line[0] for line in result[0]]
txts  = [line[1][0] for line in result[0]]
scores= [line[1][1] for line in result[0]]

im_show = draw_ocr(image, boxes, txts, scores)
Image.fromarray(im_show).save("ocr_annotated.png")
print("Saved: ocr_annotated.png")

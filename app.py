from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import os
from werkzeug.utils import secure_filename
from collections import defaultdict
from ultralytics import YOLO
import base64

app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'uploads'
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Load models (update these paths to your actual model files)
PERSON_MODEL_PATH = "models/person_detect.pt"
HELMET_MODEL_PATH = "models/helmet_detect.pt"
MOBILE_MODEL_PATH = "models/mobile_detect.pt"

# Ensure upload folder exists
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_color_name(h, s, v):
    
    # Priority 1: White (low saturation, high brightness)
    if s < 25 and v > 200:
        return "white"

    # Priority 2: Yellow — allow hue down to 15 if bright enough to avoid orange
    if 15 <= h <= 40 and s >= 50 and v >= 180:
        return "yellow"

    # No orange classification!

    # Priority 3: Green
    if 40 <= h <= 80 and s >= 70:
        return "green"

    # Priority 4: Blue
    if 90 <= h <= 130 and s >= 70:
        return "blue"

    return "unknown"

def get_hardhat_color(helmet_roi):
    hsv = cv2.cvtColor(helmet_roi, cv2.COLOR_BGR2HSV)
    
    # Mask out shadows (V < 50) and extreme glare (S < 10, V > 240)
    mask = cv2.inRange(hsv, (0, 10, 50), (255, 255, 240))
    masked_hsv = cv2.bitwise_and(hsv, hsv, mask=mask)
    
    # Extract non-masked pixels
    pixels = masked_hsv.reshape(-1, 3)
    pixels = pixels[np.all(pixels != [0, 0, 0], axis=1)]
    
    if len(pixels) == 0:
        return "unknown"
    
    # Weighted average (saturation = importance)
    h, s, v = pixels[:, 0], pixels[:, 1], pixels[:, 2]
    dominant_hue = np.average(h, weights=s)
    mean_sat = np.mean(s)
    mean_val = np.mean(v)
    
    # Classify
    return get_color_name(dominant_hue, mean_sat, mean_val)



def reduce_glare(image, threshold=220, blur_ksize=15):
    """Reduces glare from shiny surfaces."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)
    result = cv2.inpaint(image, mask, inpaintRadius=5, flags=cv2.INPAINT_TELEA)
    return result

def helmet_crop(image, helmet_boxes):
    """Crop the image focusing on the middle part of the upper half."""
    helmet_images = []
    for (x, y, w, h) in helmet_boxes:
        mid_x1 = x + w // 4
        mid_x2 = x + (3 * w) // 4
        mid_y1 = y
        mid_y2 = y + h // 2
        middle_upper_part = image[mid_y1:mid_y2, mid_x1:mid_x2]
        middle_upper_part = reduce_glare(middle_upper_part)
        helmet_images.append(middle_upper_part)
    return helmet_images

def person_detect(image, model_path):
    """Detect persons in an image."""
    person_count = 0
    person_roi_dict = {}
    model = YOLO(model_path)
    results = model.predict(image, conf=0.25)[0]

    if not results.boxes:
        return person_roi_dict, image

    for box in results.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        if x1 >= 0 and y1 >= 0 and x2 <= image.shape[1] and y2 <= image.shape[0] and x2 > x1 and y2 > y1:
            person_boxes = [(x1, y1, x2-x1, y2-y1)]
            person_roi_dict[person_count] = person_boxes
            person_count += 1
            cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 4)
            label = f"({conf:.2f})"
            label_position = (x1, y1 - 10) if y1 > 20 else (x1, y1 + 20)
            cv2.putText(image, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 2)
                
    return person_roi_dict, image

def draw_bounding_boxes_with_color_better(image, model_path):
    """Detect helmet colors."""
    model = YOLO(model_path)
    results = model.predict(image, max_det=1, conf=0.25)[0]

    if not results.boxes:
        return "none", image

    color_counts = defaultdict(int)

    for box in results.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        if x1 >= 0 and y1 >= 0 and x2 <= image.shape[1] and y2 <= image.shape[0] and x2 > x1 and y2 > y1:
            helmet_boxes = [(x1, y1, x2-x1, y2-y1)]
            helmet_images = helmet_crop(image, helmet_boxes)

            for helmet_roi in helmet_images:
                if helmet_roi.size == 0:
                    continue

                color_name = get_hardhat_color(helmet_roi)
                color_counts[color_name] += 1

                if color_name != "unknown":
                    cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 4)
                    label = f"{color_name} ({conf:.2f})"
                    label_position = (x1, y1 - 10) if y1 > 20 else (x1, y1 + 20)
                    cv2.putText(image, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 2)

    return color_name, image

def draw_bounding_boxes_mobile(image_path, detect_hat_image, model_path):
    """Detect mobile phones."""
    model = YOLO(model_path)
    results = model.predict(image_path, conf=0.25, max_det=1)[0]
    count = 0
    image = detect_hat_image

    if not results.boxes:
        return count, image

    for box in results.boxes:
        cls_id = int(box.cls.item())
        conf = float(box.conf.item())
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())

        if x1 >= 0 and y1 >= 0 and x2 <= image.shape[1] and y2 <= image.shape[0] and x2 > x1 and y2 > y1:
            count += 1
            helmet_boxes = [(x1, y1, x2-x1, y2-y1)]
            helmet_images = helmet_crop(image, helmet_boxes)

            for helmet_roi in helmet_images:
                if helmet_roi.size == 0:
                    continue

                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 0, 255), 4)
                label = f"Detected ({conf:.2f})"
                label_position = (x1, y1 - 10) if y1 > 20 else (x1, y1 + 20)
                cv2.putText(image, label, label_position, cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 2)
                
    return count, image

@app.route('/', methods=['GET'])
def index():
    return render_template('index.html')

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({'error': 'No file uploaded'}), 400
    
    file = request.files['file']
    if file.filename == '':
        return jsonify({'error': 'No selected file'}), 400
    
    if file and allowed_file(file.filename):
        # Read image directly from file stream
        file_bytes = np.frombuffer(file.read(), np.uint8)
        image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)
        image = cv2.resize(image, (640, 640))
        
        if image is None:
            return jsonify({'error': 'Could not decode image'}), 400
        
        # Process the image
        try:
            # Detect persons
            person_roi_dict, full_image = person_detect(image=image, model_path=PERSON_MODEL_PATH)

            # Process each detected person
            message = "No persons detected"
            for rois in person_roi_dict.values():
                if not rois:
                    continue
                x1, y1, width, height = rois[0]
                x2, y2 = x1 + width, y1 + height
                x1, y1 = max(0, x1), max(0, y1)
                x2, y2 = min(image.shape[1], x2), min(image.shape[0], y2)
                person_roi = image[y1:y2, x1:x2].copy()
                
                color_name, helmet_detect = draw_bounding_boxes_with_color_better(
                    person_roi, model_path=HELMET_MODEL_PATH)
                
                helmet_detect_copy = helmet_detect.copy()

                if color_name == 'yellow':
                    count, mobile_detect = draw_bounding_boxes_mobile(
                        reduce_glare(person_roi), helmet_detect_copy, model_path=MOBILE_MODEL_PATH)

                    if count != 0:
                        full_image[y1:y2, x1:x2] = mobile_detect
                        message = "Yellow Helmet Detected | Mobile Phone Detected"
                    else:
                        full_image[y1:y2, x1:x2] = helmet_detect
                        message = "Yellow Helmet Detected | Mobile Phone not Detected"
                else:
                    full_image[y1:y2, x1:x2] = helmet_detect
                    message = "Non-Yellow Helmet Detected"
            
            # Convert the result image to base64
            _, buffer = cv2.imencode('.jpg', full_image)
            result_base64 = base64.b64encode(buffer).decode('utf-8')
            
            return jsonify({
                'message': message,
                'result_image': result_base64
            }), 200
            
        except Exception as e:
            return jsonify({'error': str(e)}), 500
    
    return jsonify({'error': 'Invalid file type'}), 400

if __name__ == '__main__':
    app.run()

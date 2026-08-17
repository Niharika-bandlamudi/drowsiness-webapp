"""
Loads the trained MobileNetV3 model + MTCNN face detector,
and runs eye/mouth crop -> classification, same logic as the
Colab notebook (Cell 13), just wrapped for a single API call.
"""
import os
import io
import base64
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms, models
from facenet_pytorch import MTCNN
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_NAMES = ["Closed", "Open", "no_yawn", "yawn"]
NUM_CLASSES = len(CLASS_NAMES)
IMG_SIZE = 224

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "mobilenet_v3_best.pth")

transform = transforms.Compose([
    transforms.Resize((IMG_SIZE, IMG_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])


def _build_model():
    m = models.mobilenet_v3_large(weights=None)
    m.classifier[3] = nn.Linear(m.classifier[3].in_features, NUM_CLASSES)
    return m


def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Model weights not found at {MODEL_PATH}. "
            "Download 'mobilenet_v3_best.pth' from your Colab notebook "
            "(Files panel -> /content/mobilenet_v3_best.pth) and place it here."
        )
    model = _build_model()
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.to(DEVICE)
    model.eval()
    return model


MODEL = load_model()
MTCNN_DETECTOR = MTCNN(keep_all=False, device=DEVICE)


def _crop_region(img_array, cx, cy, box_size):
    h, w = img_array.shape[:2]
    half = box_size // 2
    x1, y1 = max(0, int(cx - half)), max(0, int(cy - half))
    x2, y2 = min(w, int(cx + half)), min(h, int(cy + half))
    return img_array[y1:y2, x1:x2]


def _crop_to_base64(crop_arr):
    if crop_arr.size == 0:
        return None
    pil_img = Image.fromarray(crop_arr)
    buf = io.BytesIO()
    pil_img.save(buf, format="JPEG")
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def _predict_crop(crop_arr):
    if crop_arr.size == 0:
        return None, 0.0
    pil_img = Image.fromarray(crop_arr)
    tensor = transform(pil_img).unsqueeze(0).to(DEVICE)
    with torch.no_grad():
        probs = torch.softmax(MODEL(tensor), dim=1)[0].cpu().numpy()
    idx = int(probs.argmax())
    return CLASS_NAMES[idx], float(probs[idx])


def analyze_frame(pil_image: Image.Image, debug: bool = False) -> dict:
    """Takes a PIL RGB image (one webcam frame), returns detection + drowsiness result.
    If debug=True, also returns the actual eye/mouth crops as base64 images so you can
    see exactly what's being fed to the model.
    """
    img_array = np.array(pil_image)

    boxes, _, landmarks = MTCNN_DETECTOR.detect(pil_image, landmarks=True)
    if boxes is None:
        return {"face_found": False}

    box = boxes[0]
    left_eye, right_eye, nose, mouth_l, mouth_r = landmarks[0]
    face_w = box[2] - box[0]

    # box size multipliers: bump these up/down if crops are too tight/loose (see debug images)
    eye_crop = _crop_region(img_array, (left_eye[0] + right_eye[0]) / 2,
                             (left_eye[1] + right_eye[1]) / 2, face_w * 0.6)
    mouth_crop = _crop_region(img_array, (mouth_l[0] + mouth_r[0]) / 2,
                               (mouth_l[1] + mouth_r[1]) / 2, face_w * 0.6)

    eye_class, eye_conf = _predict_crop(eye_crop)
    mouth_class, mouth_conf = _predict_crop(mouth_crop)

    eye_closed = eye_class == "Closed"
    is_yawning = mouth_class == "yawn"

    result = {
        "face_found": True,
        "eye_class": eye_class,
        "eye_confidence": round(eye_conf, 4),
        "mouth_class": mouth_class,
        "mouth_confidence": round(mouth_conf, 4),
        "eye_closed": eye_closed,
        "is_yawning": is_yawning,
        "is_drowsy_frame": eye_closed or is_yawning,
    }

    if debug:
        result["eye_crop_image"] = _crop_to_base64(eye_crop)
        result["mouth_crop_image"] = _crop_to_base64(mouth_crop)

    return result
import cv2
import numpy as np

def detect_modality(image_path):
    img = cv2.imread(image_path)

    if img is None:
        return "unknown"

    h, w, _ = img.shape
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    mean_intensity = np.mean(gray)
    std_intensity = np.std(gray)

    # Heuristic-based modality detection (demo-safe)
    if mean_intensity < 80 and std_intensity > 40:
        return "brain_mri"

    if mean_intensity > 120 and std_intensity < 60:
        return "chest_xray"

    if mean_intensity > 100 and std_intensity > 80:
        return "brain_ct"

    return "unknown"

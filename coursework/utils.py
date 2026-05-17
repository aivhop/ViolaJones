import numpy as np
import cv2
from PIL import Image
import customtkinter as ctk

def imread_utf8(file_path):
    """Чтение изображения"""
    try:
        image_data = np.fromfile(file_path, dtype=np.uint8)
        return cv2.imdecode(image_data, cv2.IMREAD_COLOR)
    except Exception as e:
        print(f"Ошибка загрузки: {e}")
        return None

def cv_to_ctk_image(cv_img, max_size=500):
    """Конвертирует матрицу OpenCV в изображение для CustomTkinter с сохранением пропорций"""
    color_converted = cv2.cvtColor(cv_img, cv2.COLOR_BGR2RGB)
    pil_image = Image.fromarray(color_converted)

    w, h = pil_image.size
    scale = min(max_size / w, max_size / h)
    new_w, new_h = int(w * scale), int(h * scale)

    return ctk.CTkImage(light_image=pil_image, dark_image=pil_image, size=(new_w, new_h))
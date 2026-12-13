"""Загрузка опубликованной модели и детекция на одном снимке."""
from PIL import Image, ImageOps

MODEL_ID = 'FathomNet/trash-detector'
MODEL_FILE = 'trash_mbari_09072023_640imgsz_50epochs_yolov8.pt'
BIO_CLASSES = {'eel', 'starfish', 'fish', 'crab', 'plant', 'animal_misc',
               'shells', 'bird', 'shark', 'jellyfish', 'ray'}


def load_model():
    # Веса скачиваются один раз и сохраняются в локальном кеше Hugging Face.
    from huggingface_hub import hf_hub_download
    from ultralytics import YOLO
    path = hf_hub_download(repo_id=MODEL_ID, filename=MODEL_FILE)
    return YOLO(path)


def detect(model, image, confidence=0.25):
    """Возвращает список объектов и изображение с рамками детекции."""
    image = ImageOps.exif_transpose(image).convert('RGB')
    result = model.predict(source=image, conf=confidence, imgsz=640,
                           device='cpu', verbose=False)[0]
    detections = []
    if result.boxes is not None:
        for box in result.boxes:
            label = str(result.names[int(box.cls.item())])
            x1, y1, x2, y2 = box.xyxy[0].cpu().tolist()
            detections.append({'label': label, 'confidence': float(box.conf.item()),
                               'x1': x1, 'y1': y1, 'x2': x2, 'y2': y2})
    # Ultralytics возвращает массив BGR; Pillow ожидает RGB.
    annotated = Image.fromarray(result.plot()[:, :, ::-1].copy())
    return detections, annotated


def count_objects(detections):
    """ROV и неизвестные классы не относятся к биологическим объектам."""
    trash = sum(obj['label'] == 'trash' for obj in detections)
    biota = sum(obj['label'] in BIO_CLASSES for obj in detections)
    return trash, biota

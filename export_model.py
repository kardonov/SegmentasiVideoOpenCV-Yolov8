"""Ekspor sekali: YOLOv8-seg (.pt) -> ONNX untuk dipakai cv2.dnn.
    pip install ultralytics onnx
    python export_model.py
Ganti 'n' dengan s/m/l untuk akurasi lebih tinggi (lebih lambat)."""
from ultralytics import YOLO

YOLO("yolov8n-seg.pt").export(format="onnx", imgsz=640, opset=12, simplify=True)

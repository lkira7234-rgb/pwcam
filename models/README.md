# Модели

`face_detection_yunet_2023mar.onnx` — детектор лиц YuNet из [OpenCV Zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet), лицензия Apache-2.0.

`yolov8n-pose-320.onnx` — оценка позы YOLOv8n-pose (17 ключевых точек COCO, до нескольких человек в кадре), экспорт из [Ultralytics](https://github.com/ultralytics/ultralytics) (`YOLO('yolov8n-pose.pt').export(format='onnx', imgsz=320, opset=12, simplify=True, dynamic=False, nms=False)`), вход 320×320, выход `(1, 56, 2100)`: 4 bbox + score + 17×3 keypoints. Лицензия модели — **AGPL-3.0**.

Файлы можно перекачать командой:

```powershell
python tools\download_models.py
```

YuNet скачивается из OpenCV Zoo, YOLOv8n-pose — из ветки `main` этого репозитория (raw GitHub). Если модели нет, бот попробует скачать её при старте/обработке (нужен интернет); без YuNet на OpenCV 4.x используется Haar-каскад, без модели позы рендер костей отключается (в отчёте будет «Кости: недоступны»).

# 训练

在仓库根目录运行脚本。安装运行依赖和 `training/requirements.txt`，将 Ultralytics 的初始 YOLOv8n 权重放到 `work/yolov8n.pt`。

```powershell
python training/prepare_detection_data.py
python training/train_detection_model.py
python training/validate_detection_model.py
```

生成的模型在 `work/recognition.onnx`，输入尺寸 416，类别顺序见根目录的 `detection_labels.example.json`。多数验证图来自训练截图的不同变换。

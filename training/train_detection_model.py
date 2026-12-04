from pathlib import Path
import os
import shutil

os.environ['YOLO_CONFIG_DIR'] = str(Path('work/yolo_settings').resolve())
os.environ['YOLO_AUTOINSTALL'] = 'false'

import torch
from ultralytics import YOLO

if __name__ == '__main__':
    work = Path('work').resolve()
    data = work/'detection_data/dataset.yaml'
    torch.set_num_threads(min(8,os.cpu_count() or 4))
    device = 0 if torch.cuda.is_available() else 'cpu'
    model = YOLO(str(work/'yolov8n.pt'))
    model.train(data=str(data),imgsz=416,epochs=22,batch=16,workers=0,device=device,
                project=str(work/'training_runs'),name='card_detector',exist_ok=True,
                hsv_h=.01,hsv_s=.15,hsv_v=.12,degrees=0,translate=.07,scale=.15,
                fliplr=0,mosaic=0,plots=False,verbose=False,seed=73,amp=False)
    checkpoint = Path(model.trainer.best)
    model = YOLO(str(checkpoint))
    exported = model.export(format='onnx',imgsz=416,opset=12,simplify=False,device='cpu')
    shutil.copy2(exported,work/'recognition.onnx')

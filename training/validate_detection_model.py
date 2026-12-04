from pathlib import Path
import json
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from challenge_runner import read_image
from yolo_detector import HybridVision, intersection_over_union

weights = Path(sys.argv[1] if len(sys.argv) > 1 else 'work/recognition.onnx')
model = HybridVision(weights,ROOT/'detection_labels.example.json',416)
annotations = json.loads(Path('work/detection_data/annotations.json').read_text(encoding='utf-8'))
results=[]
for filename,label,boxes in annotations:
    image=read_image(ROOT/filename)
    for scale,dx,dy in [(1,0,0),(.77,40,22),(1.14,22,39)]:
        if (scale,dx,dy)==(1,0,0):
            frame=image
        else:
            resized=cv2.resize(image,None,fx=scale,fy=scale)
            h,w=resized.shape[:2]
            frame=np.full((h+dy+23,w+dx+25,3),104,np.uint8)
            frame[dy:dy+h,dx:dx+w]=resized
        detections=model.candidates(frame,label)
        scores=[]
        for a,b,c,d in boxes:
            target=(a*scale+dx,b*scale+dy,c*scale+dx,d*scale+dy)
            scores.append(max((intersection_over_union(target,box) for box in detections),default=0))
        row={'file':filename,'scale':scale,'expected':len(boxes),'passed':sum(x>=.55 for x in scores),
             'min_iou':round(min(scores),3)}
        results.append(row)
        print(row,flush=True)
Path('work/model_validation.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
if any(row['passed']!=row['expected'] for row in results):
    raise SystemExit(1)

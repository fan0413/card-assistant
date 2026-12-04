"""Offline YOLO ONNX inference using the bundled OpenCV DNN runtime."""
import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def detect(image_path, weights, labels, size=640, confidence=.45):
    frame = cv2.imdecode(np.fromfile(image_path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError('无法读取测试截图。')
    return detect_frame(frame, load_network(weights), labels, size, confidence)


def load_network(weights):
    # The array overload works with Unicode paths and avoids the ambiguous
    # raw-bytes overload in OpenCV's Python bindings.
    return cv2.dnn.readNetFromONNX(np.fromfile(weights,dtype=np.uint8))


def detect_frame(frame, net, labels, size=640, confidence=.45):
    height, width = frame.shape[:2]
    ratio = min(size / width, size / height)
    resized = cv2.resize(frame, (max(1, round(width*ratio)), max(1, round(height*ratio))))
    rh, rw = resized.shape[:2]
    top, left = (size-rh)//2, (size-rw)//2
    padded = cv2.copyMakeBorder(resized, top, size-rh-top, left, size-rw-left,
                                cv2.BORDER_CONSTANT, value=(114,114,114))
    net.setInput(cv2.dnn.blobFromImage(padded, 1/255, swapRB=True))
    output = net.forward()
    if output.ndim != 3 or output.shape[0] != 1 or output.shape[1] != 4+len(labels):
        raise ValueError(f'不支持的输出形状 {output.shape}。需要 [1, 4+类别数, 候选数] 的 YOLOv8 检测导出。')
    detections = []
    for class_id, label in enumerate(labels):
        scores = output[0,4+class_id]
        selected = np.flatnonzero(scores >= confidence)
        boxes = []
        for i in selected:
            cx, cy, w, h = map(float, output[0,:4,i])
            x1 = max(0, min(width, round((cx-w/2-left)/ratio)))
            y1 = max(0, min(height, round((cy-h/2-top)/ratio)))
            x2 = max(x1, min(width, round((cx+w/2-left)/ratio)))
            y2 = max(y1, min(height, round((cy+h/2-top)/ratio)))
            boxes.append([x1,y1,x2-x1,y2-y1])
        if not boxes:
            continue
        keep = cv2.dnn.NMSBoxes(boxes, scores[selected].tolist(), confidence, .45)
        for i in np.asarray(keep, dtype=int).ravel():
            x,y,w,h = boxes[i]
            if w and h:
                detections.append({'label': label, 'confidence': float(scores[selected[i]]),
                                   'box': [x,y,x+w,y+h]})
    return sorted(detections, key=lambda item: item['confidence'], reverse=True)


GAME_LABELS = ('card', 'attack', 'battle_back', 'exit_confirm', 'retry',
               'retry_confirm', 'battle_reward', 'milestone_reward')


class HybridVision:
    def __init__(self, weights, labels_path, size=640):
        self.labels = json.loads(Path(labels_path).read_text(encoding='utf-8-sig'))
        if (not isinstance(self.labels, list) or not all(isinstance(x,str) for x in self.labels)
                or len(set(self.labels)) != len(self.labels) or not set(GAME_LABELS) <= set(self.labels)):
            raise ValueError('YOLO 类别文件必须包含：'+', '.join(GAME_LABELS))
        self.net = load_network(weights)
        self.size = size
        self.frame = None
        self.detections = []

    def candidates(self, frame, label):
        if frame is not self.frame:
            self.detections = detect_frame(frame,self.net,self.labels,self.size)
            self.frame = frame
        return [item['box'] for item in self.detections if item['label'] == label]

    def verify(self, frame, label, box):
        if not any(intersection_over_union(box,candidate) >= .55
                   for candidate in self.candidates(frame,label)):
            raise ValueError(f'YOLO 与模板未同时确认 {label}，未发出该次点击。')


def intersection_over_union(a,b):
    overlap = max(0,min(a[2],b[2])-max(a[0],b[0])) * max(0,min(a[3],b[3])-max(a[1],b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1])-overlap
    return overlap/union if union > 0 else 0


def run_cli(args=None):
    parser = argparse.ArgumentParser(description='YOLOv8 ONNX 离线截图识别')
    parser.add_argument('--weights', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--labels', type=Path, required=True)
    parser.add_argument('--size', type=int, default=640)
    parser.add_argument('--output', type=Path, required=True)
    options = parser.parse_args(args)
    try:
        labels = json.loads(options.labels.read_text(encoding='utf-8'))
        if (not isinstance(labels,list) or not labels or
                not all(isinstance(label,str) and label.strip() for label in labels)):
            raise ValueError('类别文件应为按训练顺序排列的非空 JSON 字符串数组。')
        if options.size <= 0:
            raise ValueError('输入尺寸必须大于零。')
        result = {'ok':True, 'detections':detect(options.image,options.weights,labels,options.size)}
    except (OSError, ValueError, cv2.error) as exc:
        result = {'ok':False, 'error':str(exc)}
    options.output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return 0 if result['ok'] else 1


if __name__ == '__main__':
    raise SystemExit(run_cli())

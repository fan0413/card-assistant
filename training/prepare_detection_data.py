from pathlib import Path
import json
import random
import sys

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = Path('work/detection_data').resolve()
sys.path.insert(0, str(ROOT))
import challenge_runner as runner

labels = json.loads((ROOT/'detection_labels.example.json').read_text(encoding='utf-8'))
reference = runner.read_image(ROOT/'reference.png')
scenes = [
    ('reference.png', 'card', runner.BOXES),
    ('cleared_reference.png','card',runner.locate(runner.read_image(ROOT/'cleared_reference.png'),reference)[0]),
    ('three_cleared_reference.png','card',runner.locate(runner.read_image(ROOT/'three_cleared_reference.png'),reference)[0]),
    ('attack_reference.png','attack',[(355,397,505,471)]),
    ('battle_reference.png','battle_back',[(19,17,70,67)]),
    ('exit_reference.png','exit_confirm',[(724,442,925,517)]),
    ('retry_reference.png','retry',[(906,539,1042,691)]),
    ('retry_confirm_reference.png','retry_confirm',[(735,501,937,573)]),
    ('settlement_reference.png','battle_reward',[(606,535,813,663)]),
    ('milestone_reference.png','milestone_reward',[(570,442,845,697)]),
]
# Keep source annotations reproducible. The third card-list source is held out.
DATA.mkdir(parents=True,exist_ok=True)
(DATA/'annotations.json').write_text(json.dumps(scenes,indent=2),encoding='utf-8')
rng = random.Random(73)

for sequence,(filename,label,boxes) in enumerate(scenes):
    image = runner.read_image(ROOT/filename)
    h,w = image.shape[:2]
    for split,repetitions in [('train',24),('val',4)]:
        if sequence == 2 and split == 'train':
            continue
        for subdir in ('images','labels'):
            (DATA/subdir/split).mkdir(parents=True,exist_ok=True)
        for sample in range(repetitions):
            size=416
            scale=(size/max(w,h))*(.98 if sample==0 else rng.uniform(.78,.99))
            nw,nh=round(w*scale),round(h*scale)
            dx=(size-nw)//2 if sample==0 else rng.randint(0,size-nw)
            dy=(size-nh)//2 if sample==0 else rng.randint(0,size-nh)
            canvas=np.full((size,size,3),114 if sample==0 else rng.randint(72,148),np.uint8)
            pixels=cv2.resize(image,(nw,nh),interpolation=cv2.INTER_AREA)
            if sample:
                gain=rng.uniform(.83,1.12)
                bias=rng.uniform(-11,11)
                pixels=np.clip(pixels.astype(np.float32)*gain+bias,0,255).astype(np.uint8)
            canvas[dy:dy+nh,dx:dx+nw]=pixels
            items=[]
            for x1,y1,x2,y2 in boxes:
                x1,x2=dx+x1*nw/w,dx+x2*nw/w
                y1,y2=dy+y1*nh/h,dy+y2*nh/h
                items.append(f'{labels.index(label)} {(x1+x2)/2/size:.6f} {(y1+y2)/2/size:.6f} {(x2-x1)/size:.6f} {(y2-y1)/size:.6f}')
            name=f'{sequence:02}_{sample:03}'
            cv2.imencode('.jpg',canvas)[1].tofile(str(DATA/'images'/split/f'{name}.jpg'))
            (DATA/'labels'/split/f'{name}.txt').write_text('\n'.join(items),encoding='utf-8')

(DATA/'dataset.yaml').write_text(f'path: {DATA.as_posix()}\ntrain: images/train\nval: images/val\nnames: {json.dumps(labels)}\n',encoding='utf-8')
print('Training images:',len(list((DATA/'images/train').glob('*.jpg'))))
print('Validation images:',len(list((DATA/'images/val').glob('*.jpg'))))

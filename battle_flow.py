"""Finite three-exit flow for card nine. No real actions on import."""
import json
import time
from pathlib import Path

import cv2
import numpy as np

from app_paths import ROOT
TARGETS = {
    'back': ('battle_reference.png', (19, 17, 70, 67)),
    'confirm': ('exit_reference.png', (724, 442, 925, 517)),
    'retry': ('retry_reference.png', (906, 539, 1042, 691)),
    'retry_confirm': ('retry_confirm_reference.png', (735, 501, 937, 573)),
}
PROMPTS = {'confirm': (575,310,830,369),
           'retry_confirm': (607,340,812,384)}


class BattleFlow:
    def __init__(self, capture, mouse, read_image, geometry, timeout=30, margin=0.25,
                 log_path=None):
        self.capture, self.mouse = capture, mouse
        self.timeout, self.margin = timeout, margin
        self.scale, self.dx, self.dy = geometry
        self.templates = {}
        self.prompts = {}
        self.events = []
        self.log_path = Path(log_path) if log_path else ROOT/'battle_log.json'
        for name, (filename, (x1, y1, x2, y2)) in TARGETS.items():
            reference = read_image(ROOT/filename)
            self.templates[name] = reference[y1:y2, x1:x2]
            if name in PROMPTS:
                a,b,c,d = PROMPTS[name]
                self.prompts[name] = reference[b:d,a:c]
        self.cache = {}
        self.verify = None

    def locate(self, frame, name):
        original = self.templates[name]
        # Window coordinates are inferred from the card list; the back control
        # is always near its top left, even when the battle background changes.
        if name == 'back':
            x1, y1 = max(0, round(self.dx)), max(0, round(self.dy))
            x2 = min(frame.shape[1], round(self.dx+150*self.scale))
            y2 = min(frame.shape[0], round(self.dy+180*self.scale))
        else:
            x1,y1 = max(0,round(self.dx+240*self.scale)),max(0,round(self.dy+250*self.scale))
            x2,y2 = min(frame.shape[1],round(self.dx+1150*self.scale)),min(frame.shape[0],round(self.dy+780*self.scale))
        roi = frame[y1:y2, x1:x2]
        if not roi.size:
            raise ValueError('Expected game area is outside the screen.')
        gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
        # A narrow range follows the game scale, rather than scanning 131 sizes
        # on every battle frame. Cache resized templates for repeated polling.
        if name not in self.cache:
            template = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            self.cache[name] = [cv2.resize(template, None, fx=s, fy=s)
                                for s in sorted(self.scale*np.arange(.90,1.101,.02),key=lambda s:abs(s-self.scale))]
        best = None
        for patch in self.cache[name]:
            h, w = patch.shape
            if h > gray.shape[0] or w > gray.shape[1]:
                continue
            _, score, _, (x, y) = cv2.minMaxLoc(
                cv2.matchTemplate(gray, patch, cv2.TM_CCOEFF_NORMED))
            if best is None or score > best[0]:
                best = score, (x+x1, y+y1, x+x1+w, y+y1+h)
            if score >= .985:
                break
        threshold = 0.88 if name == 'back' else 0.90
        if best is None or best[0] < threshold:
            raise ValueError(f'{name} not recognized')
        score, box = best
        left, top, right, bottom = box
        actual = cv2.resize(frame[top:bottom, left:right],
                            (original.shape[1], original.shape[0]))
        if np.abs(actual.astype(float)-original.astype(float)).mean() > 28:
            raise ValueError(f'{name} dimmed or covered')
        if name in self.prompts:
            refbox = TARGETS[name][1]
            scale = (right-left)/(refbox[2]-refbox[0])
            dx,dy = left-refbox[0]*scale,top-refbox[1]*scale
            a,b,c,d = PROMPTS[name]
            px1,py1,px2,py2 = [round(v) for v in (a*scale+dx,b*scale+dy,c*scale+dx,d*scale+dy)]
            if px1 < 0 or py1 < 0 or px2 > frame.shape[1] or py2 > frame.shape[0]:
                raise ValueError('Confirmation prompt outside screen')
            prompt = cv2.cvtColor(self.prompts[name],cv2.COLOR_BGR2GRAY)
            actual_prompt = cv2.resize(cv2.cvtColor(frame[py1:py2,px1:px2],cv2.COLOR_BGR2GRAY),
                                      (prompt.shape[1],prompt.shape[0]))
            prompt_score = float(cv2.matchTemplate(actual_prompt,prompt,cv2.TM_CCOEFF_NORMED)[0,0])
            if not np.isfinite(prompt_score) or prompt_score < .83:
                raise ValueError('Wrong confirmation dialog')
        return box, float(score)

    def wait_click(self, name, cycle):
        import random
        deadline = time.monotonic()+self.timeout
        previous = None
        while time.monotonic() < deadline:
            self.mouse.failSafeCheck()
            try:
                frame = self.capture()
                box, score = self.locate(frame, name)
            except ValueError:
                previous = None
                time.sleep(0.05)
                continue
            # Back is clicked on its first high-confidence observation for speed.
            # Confirmation and retry require two stable observations.
            stable = previous is not None and max(abs(a-b) for a, b in zip(box, previous)) <= 3
            if name == 'back' or stable:
                if time.monotonic() >= deadline:
                    break
                if self.verify is not None:
                    label = {'back':'battle_back','confirm':'exit_confirm'}.get(name,name)
                    self.verify(frame,label,box)
                x1, y1, x2, y2 = box
                mx, my = round((x2-x1)*self.margin), round((y2-y1)*self.margin)
                x, y = random.randint(x1+mx, x2-mx-1), random.randint(y1+my, y2-my-1)
                self.mouse.click(x, y)
                self.events.append({'cycle': cycle, 'action': name,
                                    'point': [x, y], 'confidence': score})
                print(f'Cycle {cycle}/3: clicked {name} at ({x}, {y})', flush=True)
                return
            previous = box
            time.sleep(0.05)
        raise ValueError(f'Timed out waiting for {name}; no repeated click performed.')

    def run(self):
        try:
            for cycle in range(1, 4):
                self.wait_click('back', cycle)
                self.wait_click('confirm', cycle)
                self.wait_click('retry', cycle)
                self.wait_click('retry_confirm', cycle)
            print('Three exits, retries and retry confirmations complete. Leave final battle running.',
                  flush=True)
        finally:
            self.log_path.write_text(
                json.dumps(self.events, indent=2), encoding='utf-8')

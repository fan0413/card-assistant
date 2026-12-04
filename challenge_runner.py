"""Reference-based recognition of a 3 x 3 card list; preview by default."""
import argparse
import ctypes
import json
import random
import time
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import ImageGrab
from input_backend import get_backend, get_input_device, set_backend, AdbBackend, DEFAULT_ADB, DEFAULT_DEVICE
from template_matcher import find_template

from app_paths import ROOT
ANCHOR = (560, 65, 870, 125)
BOXES = [(x, y, x + 356, y + 136) for y in (158, 309, 459)
         for x in (165, 535, 905)]
ATTACK_BOX = (355, 397, 505, 471)
last_captured_frame = None
hybrid_vision = None


def verify_target(frame, label, box):
    if hybrid_vision is not None:
        hybrid_vision.verify(frame, label, box)


def locate_attack(frame, reference):
    """Find the complete attack button, including its text and border."""
    left, top, right, bottom = ATTACK_BOX
    original = reference[top:bottom, left:right]
    template = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    score,_,box = find_template(gray,template,'attack',.92)
    x1, y1, x2, y2 = box
    actual = cv2.resize(frame[y1:y2, x1:x2], (right-left, bottom-top))
    if np.abs(actual.astype(float)-original.astype(float)).mean() > 22:
        raise ValueError('Attack button is dimmed or covered.')
    return box, float(score)


def wait_and_attack(reference, timeout, margin, output):
    input_device = get_input_device()
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        input_device.failSafeCheck()
        try:
            first, _ = locate_attack(capture(), reference)
            time.sleep(0.05)
            frame = capture()
            current, score = locate_attack(frame, reference)
            if max(abs(a-b) for a, b in zip(first, current)) > 3:
                continue
        except ValueError:
            time.sleep(0.08)
            continue
        if time.monotonic() >= deadline:
            break
        x, y = point_in(current, margin)
        verify_target(frame, 'attack', current)
        input_device.click(x, y)
        print(f'Clicked ATTACK at ({x}, {y}); confidence={score:.3f}', flush=True)
        return
    raise ValueError('Timed out waiting for a stable attack button. Stopped.')


def read_image(path):
    result = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), cv2.IMREAD_COLOR)
    if result is None:
        raise ValueError(f'Cannot read image: {path}')
    return result


def capture():
    global last_captured_frame
    backend = get_backend()
    last_captured_frame = backend.capture() if backend is not None else cv2.cvtColor(np.asarray(ImageGrab.grab()), cv2.COLOR_RGB2BGR)
    return last_captured_frame


def card_statuses(frame, boxes):
    """Require the supplied clear stamp, rather than darkness alone."""
    _,templates = clear_assets()
    states = []
    for x1, y1, x2, y2 in boxes:
        card = cv2.resize(frame[y1:y2, x1:x2], (356, 136))
        roi = card[:115, 225:]
        gray = cv2.cvtColor(roi,cv2.COLOR_BGR2GRAY)
        done = False
        for template,template_gray in templates:
            scores = cv2.matchTemplate(gray,template_gray,
                                       cv2.TM_CCOEFF_NORMED)
            _, score, _, (x, y) = cv2.minMaxLoc(scores)
            patch = roi[y:y+template.shape[0], x:x+template.shape[1]]
            error = np.abs(patch.astype(float)-template.astype(float)).mean()
            if score >= .86 and error < 30:
                done = True
                break
        states.append(done)
    return states


@lru_cache(maxsize=1)
def clear_assets():
    cleared = read_image(ROOT/'cleared_reference.png')
    stamp = cleared[235:307,436:505]
    templates = []
    for scale in np.arange(.9,1.101,.01):
        color = cv2.resize(stamp,None,fx=scale,fy=scale)
        templates.append((color,cv2.cvtColor(color,cv2.COLOR_BGR2GRAY)))
    return cleared[215:351,157:513],templates


def locate(frame, reference, fast_only=False):
    """Locate the header at multiple scales, then verify all nine card borders."""
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    ax, ay, ar, ab = ANCHOR
    template = cv2.cvtColor(reference[ay:ab, ax:ar], cv2.COLOR_BGR2GRAY)
    score,scale,(hx,hy,_,_) = find_template(gray,template,'cards',.86,cached_only=fast_only)
    dx, dy = hx - ax * scale, hy - ay * scale
    boxes = []
    for left, top, right, bottom in BOXES:
        x1, y1, x2, y2 = [int(round(v)) for v in
                          (left*scale+dx, top*scale+dy,
                           right*scale+dx, bottom*scale+dy)]
        if x1 < 0 or y1 < 0 or x2 > frame.shape[1] or y2 > frame.shape[0]:
            raise ValueError('Some cards are outside the screen. No click performed.')
        boxes.append((x1, y1, x2, y2))
    states = card_statuses(frame, boxes)
    cleared,_ = clear_assets()
    for index, ((left, top, right, bottom), (x1, y1, x2, y2), done) in enumerate(zip(BOXES, boxes, states)):
        actual = cv2.resize(frame[y1:y2, x1:x2], (right-left, bottom-top))
        expected = cleared if done else reference[top:bottom, left:right]
        # Only compare the surrounding border; ignore player names and avatars.
        mask = np.zeros(expected.shape[:2], np.uint8)
        mask[:7, :] = mask[-7:, :] = 1
        mask[:, :7] = mask[:, -7:] = 1
        # Ignore the active-target arrow / clear stamp at the upper right.
        mask[:55, 240:] = 0
        error = float(np.abs(actual.astype(float)-expected.astype(float))[mask > 0].mean())
        if error > 24:
            # Header and card positions can differ by a few pixels after
            # emulator resizing. Find the best border within four reference
            # pixels, then apply the same color-error threshold as before.
            pad = max(2,round(4*scale))
            sx,sy = max(0,x1-pad),max(0,y1-pad)
            ex,ey = min(frame.shape[1],x2+pad),min(frame.shape[0],y2+pad)
            patch = cv2.resize(expected,(x2-x1,y2-y1))
            border = cv2.resize(mask,(x2-x1,y2-y1),interpolation=cv2.INTER_NEAREST)
            scores = cv2.matchTemplate(frame[sy:ey,sx:ex],patch,cv2.TM_SQDIFF,mask=border)
            _,_,(rx,ry),_ = cv2.minMaxLoc(scores)
            bx,by = sx+rx,sy+ry
            candidate = cv2.resize(frame[by:by+y2-y1,bx:bx+x2-x1],(right-left,bottom-top))
            aligned_error = float(np.abs(candidate.astype(float)-expected.astype(float))[mask>0].mean())
            if aligned_error > 24:
                raise ValueError(f'Card {index+1} border mismatch (error={aligned_error:.1f}); '
                                 'check window visibility/scale. No click performed.')
            boxes[index] = (bx,by,bx+x2-x1,by+y2-y1)
    return boxes, float(score)


def wait_for_clear(index, reference, timeout, settlement=None, previous_states=None, milestone=None):
    input_device = get_input_device()
    from challenge_progress import ClearResult
    deadline = time.monotonic()+timeout
    dismissed = {'battle':False,'milestone':False}
    previous = {'battle':None,'milestone':None}
    refresh_previous = None
    print(f'Waiting for card {index+1}: '+('victory settlement and refreshed list.' if index == 8
          else 'clear stamp on the card list.'), flush=True)
    while time.monotonic() < deadline:
        input_device.failSafeCheck()
        try:
            frame = capture()
            boxes, _ = locate(frame, reference, fast_only=True)
            states = card_statuses(frame, boxes)
            milestone_ready = milestone is None or dismissed['milestone']
            if index < 8 and states[index] and milestone_ready:
                print(f'Card {index+1} confirmed cleared.', flush=True)
                return ClearResult(states)
            # The final win removes the old round's stamps. Require that the
            # first eight were cleared beforehand and that we dismissed the
            # final victory page, then observe a clean list twice.
            if (index == 8 and dismissed['battle'] and milestone_ready and previous_states is not None
                    and len(previous_states) == 9 and all(previous_states[:8])
                    and not any(states)):
                if refresh_previous is not None and max(
                    abs(a-b) for old,new in zip(refresh_previous,boxes)
                    for a,b in zip(old,new)) <= 3:
                    print('Card 9 victory confirmed: new challenge list detected. No new-round clicks.',flush=True)
                    return ClearResult(states, refreshed=True)
                refresh_previous = boxes
            else:
                refresh_previous = None
        except ValueError:
            refresh_previous = None
            for kind,detector in (('milestone',milestone),('battle',settlement)):
                if detector is None or dismissed[kind]:
                    continue
                try:
                    blank, score = detector.locate(frame)
                except ValueError:
                    previous[kind] = None
                else:
                    stable = previous[kind] is not None and max(abs(a-b) for a,b in zip(blank,previous[kind])) <= 3
                    if stable and time.monotonic() < deadline:
                        if hybrid_vision is not None:
                            verify_target(frame, kind+'_reward', detector.bag_on_screen())
                        x, y = point_in(blank, .25)
                        input_device.click(x, y)
                        dismissed[kind] = True
                        print(f'Card {index+1}: {kind} reward dismissed once at ({x}, {y}); confidence={score:.3f}',flush=True)
                    previous[kind] = blank
                    # A frame is used for only one reward type. The next
                    # overlay must be recognized from a fresh screenshot.
                    break
        time.sleep(0.08)
    raise ValueError(f'Card {index+1} completion proof not observed before timeout. Stopped.')


def point_in(box, margin):
    left, top, right, bottom = box
    mx, my = int((right-left)*margin), int((bottom-top)*margin)
    return random.randint(left+mx, right-mx-1), random.randint(top+my, bottom-my-1)


def card_click_area(box):
    """Exclude the avatar, its decorations and the upper-right status badge."""
    left,top,right,bottom = box
    width,height = right-left,bottom-top
    return (round(left+.55*width),round(top+.32*height),
            round(left+.85*width),round(top+.65*height))


def save_preview(frame, boxes, margin, destination, states=None, card_targets=False):
    result = frame.copy()
    records = []
    for index, box in enumerate(boxes, 1):
        x1, y1, x2, y2 = box
        target = card_click_area(box) if card_targets else box
        x, y = point_in(target, margin)
        cv2.rectangle(result, (x1, y1), (x2, y2), (0, 200, 0), 3)
        done = states is not None and states[index-1]
        cv2.putText(result, f'{index} DONE' if done else str(index), (x1+12, y1+28), cv2.FONT_HERSHEY_SIMPLEX,
                    0.9, (0, 0, 240), 2)
        if not done:
            if card_targets:
                a,b,c,d = target
                cv2.rectangle(result,(a,b),(c,d),(255,200,0),2)
            cv2.drawMarker(result, (x, y), (0, 0, 255), cv2.MARKER_CROSS, 20, 2)
        records.append({'order': index, 'box': box, 'cleared': done,
                        'click_area': None if done else target,
                        'example_point': None if done else [x, y]})
    destination.parent.mkdir(parents=True, exist_ok=True)
    cv2.imencode('.png', result)[1].tofile(str(destination))
    destination.with_suffix('.json').write_text(json.dumps(records, indent=2), encoding='utf-8')
    print(f'Preview: {destination}')


def main():
    global last_captured_frame, hybrid_vision
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--image', type=Path, help='Offline screenshot; never clicks')
    parser.add_argument('--yolo-weights', type=Path)
    parser.add_argument('--yolo-labels', type=Path)
    parser.add_argument('--yolo-size', type=int, default=640)
    parser.add_argument('--backend', choices=['desktop','adb'],default='desktop')
    parser.add_argument('--adb-path',default=DEFAULT_ADB)
    parser.add_argument('--device',default=DEFAULT_DEVICE)
    parser.add_argument('--click', action='store_true', help='Enable real mouse clicks')
    parser.add_argument('--full-clear', action='store_true', help='Run the complete nine-card workflow')
    parser.add_argument('--stage', choices=['cards', 'attack'], default='cards',
                        help='Which screen to preview; attack starts at an open popup')
    parser.add_argument('--cards-only', action='store_true', help='Disable the attack step')
    parser.add_argument('--attack-timeout', type=float, default=15.0)
    parser.add_argument('--battle-timeout', type=float, default=30.0,
                        help='Timeout for each ninth-card battle transition')
    parser.add_argument('--clear-timeout', type=float, default=180.0,
                        help='Wait for the cleared card to reappear on the list')
    parser.add_argument('--start', type=int, choices=range(1, 10), default=1)
    parser.add_argument('--count', type=int, choices=range(1, 10), default=9)
    parser.add_argument('--interval', type=float, default=2.0)
    parser.add_argument('--delay', type=float, default=1.0)
    parser.add_argument('--margin', type=float, default=0.20)
    parser.add_argument('--output', type=Path, default=ROOT/'preview.png')
    args = parser.parse_args()
    hybrid_vision = None
    if bool(args.yolo_weights) != bool(args.yolo_labels) or args.yolo_size <= 0:
        parser.error('YOLO requires weights, labels and a positive input size')
    if args.yolo_weights:
        from yolo_detector import HybridVision
        hybrid_vision = HybridVision(args.yolo_weights,args.yolo_labels,args.yolo_size)
        print('识别模型已加载。',flush=True)
    if args.full_clear:
        if args.stage != 'cards' or args.cards_only:
            parser.error('--full-clear requires the card list and attack flow')
        args.start, args.count = 1, 9
    if args.image and args.click:
        parser.error('--image cannot be combined with --click')
    if not 0.1 <= args.margin < 0.45 or args.interval < 0.5 or args.delay < 0:
        parser.error('margin: [0.1, 0.45); interval >= 0.5; delay >= 0')
    if args.attack_timeout <= 0:
        parser.error('attack-timeout must be positive')
    if args.battle_timeout <= 0:
        parser.error('battle-timeout must be positive')
    if args.clear_timeout <= 0:
        parser.error('clear-timeout must be positive')
    if args.stage == 'attack' and args.cards_only:
        parser.error('--stage attack cannot be combined with --cards-only')
    set_backend(None)
    if args.backend == 'adb' and not args.image:
        backend = AdbBackend(args.adb_path,args.device)
        backend.connect()
        set_backend(backend)
    reference = read_image(ROOT/'reference.png')
    attack_reference = read_image(ROOT/'attack_reference.png')
    if args.image:
        frame = read_image(args.image)
        last_captured_frame = frame
    else:
        print((f'ADB background capture in {args.delay} seconds; game window may be covered.'
               if args.backend == 'adb' else f'Switch to the game. Capturing in {args.delay} seconds.'),flush=True)
        time.sleep(args.delay)
        frame = capture()
    if args.stage == 'attack':
        box, score = locate_attack(frame, attack_reference)
        boxes = [box]
        print(f'Recognized attack button; confidence={score:.3f}')
    else:
        boxes, score = locate(frame, reference)
        print(f'Recognized 9 cards; header confidence={score:.3f}')
    states = card_statuses(frame, boxes) if args.stage == 'cards' else None
    for box in boxes:
        verify_target(frame,'attack' if states is None else 'card',box)
    save_preview(frame, boxes, args.margin, args.output, states, args.stage == 'cards')
    workflow = None
    if args.full_clear:
        from challenge_progress import FullClear
        workflow = FullClear()
        workflow.update(states, '列表识别完成')
    if not args.click:
        print('Preview only. Add --click to enable mouse actions.')
        return
    input_device = get_input_device()
    input_device.FAILSAFE = True
    input_device.PAUSE = 0.02
    print('F8 or Ctrl+C to stop.' if args.backend == 'adb' else
          'Move the mouse to a screen corner or press Ctrl+C to stop.',flush=True)
    if args.stage == 'attack':
        if args.start == 9:
            parser.error('For card 9 start from the card list: --click --start 9')
        wait_and_attack(attack_reference, args.attack_timeout, args.margin,
                        ROOT/'attack_preview.png')
        print('Attack clicked once. Stopped; battle/return flow is not configured.')
        return
    ninth_refreshed = False
    for index in range(args.start-1, min(9, args.start-1+args.count)):
        # Require two matching observations before every click.
        first, _ = locate(capture(), reference)
        time.sleep(0.05)
        frame = capture()
        current, _ = locate(frame, reference)
        if max(abs(a-b) for a, b in zip(first[index], current[index])) > 3:
            raise ValueError('The interface is moving. Stopped.')
        # Recheck the latest screenshot immediately before choosing the card.
        previous_clear_states = card_statuses(frame, current)
        if previous_clear_states[index]:
            print(f'Skip card {index+1}: already cleared.', flush=True)
            if workflow:
                workflow.update(card_statuses(frame, current), '跳过已通关卡片', index+1)
            continue
        if workflow:
            workflow.update(card_statuses(frame, current), '挑战中', index+1)
        x, y = point_in(card_click_area(current[index]), args.margin)
        verify_target(frame,'card',current[index])
        input_device.click(x, y)
        print(f'Clicked card {index+1} at ({x}, {y})', flush=True)
        if not args.cards_only:
            from reward_detector import Settlement, MilestoneReward
            settlement = Settlement(read_image(ROOT/'settlement_reference.png'),
                                    (current[index][2]-current[index][0])/356)
            expected_count = sum(previous_clear_states)+1
            milestone = (MilestoneReward(read_image(ROOT/'milestone_reference.png'),
                                         (current[index][2]-current[index][0])/356)
                         if expected_count in (3,6,9) else None)
            # Load battle references before initiating attack, keeping the path
            # from attack to the first back-button observation short.
            battle = None
            if index == 8:
                from battle_flow import BattleFlow
                scale = (current[index][2]-current[index][0])/356
                geometry = (scale, current[index][0]-905*scale,
                            current[index][1]-459*scale)
                battle = BattleFlow(capture, input_device, read_image, geometry,
                                    args.battle_timeout, args.margin)
                if hybrid_vision is not None:
                    battle.verify = verify_target
            wait_and_attack(attack_reference, args.attack_timeout, args.margin,
                            ROOT/'attack_preview.png')
            if battle is not None:
                if workflow:
                    workflow.update(workflow.cleared, '第九张：退出重挑战三次', 9)
                battle.run()
            if workflow:
                workflow.update(workflow.cleared, '等待通关及阶段奖励' if milestone is not None
                                else '等待通关并返回列表', index+1)
            result = wait_for_clear(index, reference, args.clear_timeout, settlement, previous_clear_states,milestone)
            ninth_refreshed = result.refreshed
            states = [True]*9 if result.refreshed else result.states
            if workflow:
                workflow.update(states, '第九张已通关，列表已刷新' if result.refreshed else '已确认通关', index+1)
            continue
        time.sleep(args.interval)
    if workflow:
        frame = capture()
        boxes, _ = locate(frame, reference)
        workflow.finish(card_statuses(frame, boxes), refresh_confirmed=ninth_refreshed)
    print('Selected card range processed. Stopped.', flush=True)


def run_cli():
    try:
        main()
    except (ValueError, OSError, cv2.error, KeyboardInterrupt) as exc:
        if last_captured_frame is not None and not isinstance(exc, KeyboardInterrupt):
            diagnostic = ROOT/'recognition_failure.png'
            cv2.imencode('.png',last_captured_frame)[1].tofile(str(diagnostic))
            print(f'Failure screenshot: {diagnostic}',flush=True)
        print(f'STOP: {exc}')
        raise SystemExit(1)


if __name__ == '__main__':
    run_cli()

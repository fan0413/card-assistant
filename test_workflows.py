"""Offline regression checks. These tests never send real mouse input."""
import contextlib
import io
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np

import battle_flow
from template_matcher import match_cache
import challenge_runner as c
from reward_detector import Settlement,MilestoneReward
from challenge_progress import FullClear
from input_backend import AdbBackend, set_backend


class WorkflowTests(unittest.TestCase):
    def test_milestone_reward_requires_list_background_and_continue_prompt(self):
        reward = c.read_image(c.ROOT/'milestone_reference.png')
        detector = MilestoneReward(reward,1)
        self.assertEqual(detector.locate(reward)[0],(980,705,1160,738))
        scaled = cv2.resize(reward,None,fx=.75,fy=.75)
        self.assertLess(abs(MilestoneReward(reward,.75).locate(scaled)[0][0]-735),3)
        hidden = reward.copy()
        hidden[746:789,607:807] = 0
        for frame in (hidden,c.read_image(c.ROOT/'reference.png'),
                      c.read_image(c.ROOT/'settlement_reference.png')):
            with self.assertRaises(ValueError):
                detector.locate(frame)

    def test_retry_has_its_own_confirmation_every_cycle(self):
        images = {name:c.read_image(c.ROOT/filename)
                  for name,(filename,_) in battle_flow.TARGETS.items()}
        sequence = []
        for _ in range(3):
            sequence.extend([images['back'],images['confirm'],images['confirm'],
                             images['retry'],images['retry'],
                             images['retry_confirm'],images['retry_confirm']])
        frames = iter(sequence)
        clicks = []
        mouse = SimpleNamespace(click=lambda x,y:clicks.append((x,y)),failSafeCheck=lambda:None)
        flow = battle_flow.BattleFlow(lambda:next(frames),mouse,c.read_image,(1,0,0))
        with patch.object(battle_flow.time,'sleep',lambda _:None), \
             patch.object(type(flow.log_path),'write_text',return_value=0), \
             contextlib.redirect_stdout(io.StringIO()):
            flow.run()
        self.assertEqual(len(clicks),12)
        self.assertEqual([event['action'] for event in flow.events],
                         ['back','confirm','retry','retry_confirm']*3)
        with self.assertRaises(ValueError):
            flow.locate(images['confirm'],'retry_confirm')
        with self.assertRaises(ValueError):
            flow.locate(images['retry_confirm'],'confirm')

    def test_fast_scene_cache_recovers_translation_and_rejects_occlusion(self):
        reference = c.read_image(c.ROOT/'reference.png')
        match_cache.clear()
        for scale in (.7,1.25):
            image = cv2.resize(reference,None,fx=scale,fy=scale)
            frame = np.zeros((image.shape[0]+80,image.shape[1]+150,3),np.uint8)
            frame[20:20+image.shape[0],50:50+image.shape[1]] = image
            boxes,_ = c.locate(frame,reference)
            self.assertLess(abs(boxes[0][0]-(165*scale+50)),3)
        with self.assertRaises(ValueError):
            c.locate(np.zeros_like(frame),reference,fast_only=True)

    def test_card_points_exclude_avatar_for_all_margins_and_scales(self):
        for scale in (.5,.75,1.,1.8):
            for original in c.BOXES:
                box = tuple(round(v*scale+40) for v in original)
                left,top,right,bottom = box
                area = c.card_click_area(box)
                for margin in (.1,.2,.44):
                    for _ in range(100):
                        x,y = c.point_in(area,margin)
                        self.assertGreaterEqual(x,left+.54*(right-left))
                        self.assertLess(x,left+.86*(right-left))
                        self.assertGreaterEqual(y,top+.30*(bottom-top))
                        self.assertLess(y,top+.67*(bottom-top))
    def test_adb_taps_use_android_pixels_without_mouse_input(self):
        backend = AdbBackend(sys.executable)
        backend.failSafeCheck = lambda: None
        backend.PAUSE = 0
        frame = np.zeros((1440,2560,3),np.uint8)
        raw = cv2.imencode('.png',frame)[1].tobytes()
        calls = []
        def execute(args,device=True):
            calls.append(args)
            return raw if args[0] == 'exec-out' else b''
        with patch.object(backend,'_run',execute):
            screenshot = backend.capture()
            self.assertEqual(screenshot.shape[:2],(802,1426))
            backend.click(713,401)
            self.assertEqual(calls[-1],['shell','input','tap','1280','720'])
            before = len(calls)
            with self.assertRaises(ValueError):
                backend.click(-1,401)
            self.assertEqual(len(calls),before)

    def test_adb_capture_error_does_not_use_desktop(self):
        backend = AdbBackend(sys.executable)
        backend.failSafeCheck = lambda: None
        set_backend(backend)
        try:
            with patch.object(backend,'_run',lambda *args: b'invalid'), \
                 patch.object(c.ImageGrab,'grab',side_effect=AssertionError('Desktop capture forbidden')):
                with self.assertRaises(ValueError):
                    c.capture()
        finally:
            set_backend(None)

    def test_adb_disconnected_device_stops(self):
        backend = AdbBackend(sys.executable)
        with patch.object(backend,'_run',side_effect=ValueError('device offline')):
            with self.assertRaises(ValueError):
                backend.connect()

    def test_three_cleared_cards_with_animated_stamp_size(self):
        reference = c.read_image(c.ROOT/'reference.png')
        frame = c.read_image(c.ROOT/'three_cleared_reference.png')
        boxes,_ = c.locate(frame,reference)
        self.assertEqual(c.card_statuses(frame,boxes),[True]*3+[False]*6)
        covered = frame.copy()
        x1,y1,x2,y2 = boxes[4]
        covered[y1:y2,x1:x2] = 0
        for bad in (covered,(frame*.45).astype(np.uint8)):
            with self.assertRaises(ValueError):
                c.locate(bad,reference)

    def test_settlement_requires_bag_and_prompt(self):
        reward = c.read_image(c.ROOT/'settlement_reference.png')
        detector = Settlement(reward, 1)
        box, _ = detector.locate(reward)
        self.assertEqual(box, (1000, 720, 1200, 755))
        no_prompt = reward.copy()
        no_prompt[755:795, 619:825] = 0
        for frame in (no_prompt, (reward*.45).astype(np.uint8),
                      c.read_image(c.ROOT/'retry_reference.png')):
            with self.assertRaises(ValueError):
                detector.locate(frame)
        scaled = cv2.resize(reward, None, fx=.75, fy=.75)
        self.assertLess(abs(Settlement(reward, .75).locate(scaled)[0][0]-750), 3)

    def test_full_clear_requires_all_nine(self):
        with contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                FullClear().finish([True]*8+[False])
            with self.assertRaises(ValueError):
                FullClear().finish([False]*9, refresh_confirmed=True)
            flow = FullClear()
            flow.update([True]*9, '胜利已验证')
            flow.finish([False]*9, refresh_confirmed=True)

    def test_fresh_list_alone_is_not_final_victory(self):
        cards = c.read_image(c.ROOT/'reference.png')
        mouse = SimpleNamespace(click=lambda *args: self.fail('Unexpected click'),
                                failSafeCheck=lambda: None)
        with patch.dict(sys.modules, {'pyautogui': mouse}), \
             patch.object(c, 'capture', lambda: cards), \
             patch.object(c, 'locate', lambda *args,**kwargs: (c.BOXES,1.)), \
             patch.object(c, 'card_statuses', lambda *args: [False]*9), \
             patch.object(c.time, 'sleep', lambda _: None), \
             contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(ValueError):
                c.wait_for_clear(8,cards,.02,previous_states=[True]*8+[False])

    def test_full_flow_skips_first_and_dismisses_each_reward_once(self):
        cards = c.read_image(c.ROOT/'reference.png')
        reward = c.read_image(c.ROOT/'settlement_reference.png')
        milestone = c.read_image(c.ROOT/'milestone_reference.png')
        cleared = [True]+[False]*8
        model = {'scene': 'list', 'card': None}
        events = []

        def capture():
            if model['scene'] == 'pre_milestone':
                if model.pop('flash',False):
                    return cards
                model['scene'] = 'milestone'
            if model['scene'] == 'milestone':
                return milestone
            return cards if model['scene'] == 'list' else reward

        def locate(frame, reference, **kwargs):
            if model['scene'] not in ('list','pre_milestone'):
                raise ValueError('Not on the card list')
            return c.BOXES, 1.

        def click(x, y):
            if model['scene'] == 'list':
                index = next(i for i, (a,b,d,e) in enumerate(c.BOXES)
                             if a < x < d and b < y < e)
                self.assertFalse(cleared[index])
                a,b,d,e = c.card_click_area(c.BOXES[index])
                self.assertTrue(a <= x < d and b <= y < e)
                model.update(scene='popup', card=index)
                events.append(('card', index+1))
            elif model['scene'] == 'reward':
                self.assertTrue(1000 < x < 1200 and 720 < y < 755)
                if model['card'] == 8:
                    cleared[:] = [False]*9
                else:
                    cleared[model['card']] = True
                events.append(('dismiss', model['card']+1))
                if model['card'] in (2,5,8):
                    model.update(scene='pre_milestone',flash=True)
                else:
                    model['scene'] = 'list'
            elif model['scene'] == 'milestone':
                self.assertTrue(980 < x < 1160 and 705 < y < 738)
                events.append(('milestone',model['card']+1))
                model['scene'] = 'list'
            else:
                self.fail('Unexpected mouse action')

        def attack(*args):
            self.assertEqual(model['scene'], 'popup')
            events.append(('attack', model['card']+1))
            model['scene'] = 'battle' if model['card'] == 8 else 'reward'

        def ninth():
            self.assertEqual(model['card'], 8)
            self.assertEqual(model['scene'], 'battle')
            for _ in range(3):
                events.extend([('back', 9), ('confirm', 9), ('retry', 9),('retry_confirm',9)])
            model['scene'] = 'reward'

        mouse = SimpleNamespace(click=click, failSafeCheck=lambda: None)
        output = io.StringIO()
        with patch.dict(sys.modules, {'pyautogui': mouse}), \
             patch.object(c, 'capture', capture), \
             patch.object(c, 'locate', locate), \
             patch.object(c, 'card_statuses', lambda *args: cleared.copy()), \
             patch.object(c, 'save_preview', lambda *args: None), \
             patch.object(c, 'wait_and_attack', attack), \
             patch.object(c.time, 'sleep', lambda _: None), \
             patch.object(battle_flow, 'BattleFlow', lambda *args: SimpleNamespace(run=ninth)), \
             patch.object(sys, 'argv', ['challenge_runner.py', '--full-clear', '--click', '--delay', '0']), \
             contextlib.redirect_stdout(output):
            c.main()
        self.assertEqual([i for action,i in events if action == 'card'], list(range(2,10)))
        self.assertEqual([i for action,i in events if action == 'dismiss'], list(range(2,10)))
        self.assertEqual([i for action,i in events if action == 'milestone'],[3,6,9])
        self.assertEqual(sum(action == 'retry' for action,_ in events), 3)
        self.assertFalse(any(cleared))
        self.assertIn('全部通关', output.getvalue())
        self.assertIn('列表已刷新', output.getvalue())


if __name__ == '__main__':
    unittest.main()

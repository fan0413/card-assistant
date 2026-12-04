"""Screen/mouse transport. ADB mode never moves the Windows mouse."""
import ctypes
import os
from pathlib import Path
import subprocess
import time

import cv2
import numpy as np

DEFAULT_ADB = r'D:\Program Files\Netease\MuMu\nx_main\adb.exe'
DEFAULT_DEVICE = '127.0.0.1:16384'
_backend = None


def set_backend(backend):
    global _backend
    _backend = backend


def get_backend():
    return _backend


def get_input_device():
    if _backend is not None:
        return _backend
    import pyautogui
    return pyautogui


class AdbBackend:
    def __init__(self, executable=DEFAULT_ADB, device=DEFAULT_DEVICE):
        self.executable, self.device = str(executable), str(device).strip()
        self.native_size = self.view_size = None
        self.PAUSE = .02
        if not Path(self.executable).is_file():
            raise ValueError('ADB executable not found. Check connection settings.')
        if not self.device or self.device.startswith('-'):
            raise ValueError('ADB device address is invalid.')

    def _run(self, arguments, device=True):
        command = [self.executable]+(['-s', self.device] if device else [])+list(arguments)
        try:
            result = subprocess.run(command, capture_output=True, timeout=15,
                                    creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
        except (OSError,subprocess.TimeoutExpired) as exc:
            raise ValueError(f'ADB connection failed: {exc}') from exc
        if result.returncode:
            detail = result.stderr.decode('utf-8',errors='replace').strip()
            raise ValueError(f'ADB command failed: {detail}')
        return result.stdout

    def connect(self):
        if ':' in self.device:
            self._run(['connect',self.device],device=False)
        if self._run(['get-state']).strip() != b'device':
            raise ValueError('ADB device is not ready. Keep emulator running.')
        print(f'ADB connected: {self.device}. Windows mouse will not move.',flush=True)

    def capture(self):
        self.failSafeCheck()
        raw = self._run(['exec-out','screencap','-p'])
        frame = cv2.imdecode(np.frombuffer(raw,dtype=np.uint8),cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError('ADB did not return a valid screenshot.')
        height,width = frame.shape[:2]
        if width < height:
            raise ValueError('Game must remain in landscape orientation.')
        self.native_size = (width,height)
        # Recognition uses a stable coordinate space regardless of emulator
        # window size. Tap coordinates are converted back to Android pixels.
        factor = min(1.,1426/width)
        self.view_size = (round(width*factor),round(height*factor))
        return cv2.resize(frame,self.view_size,interpolation=cv2.INTER_AREA) if factor < 1 else frame

    def failSafeCheck(self):
        if os.name == 'nt' and ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000:
            raise KeyboardInterrupt('F8 stop requested')

    def click(self,x,y):
        self.failSafeCheck()
        if self.native_size is None or self.view_size is None:
            raise ValueError('Capture the Android screen before clicking.')
        vw,vh = self.view_size
        nw,nh = self.native_size
        if not (0 <= x < vw and 0 <= y < vh):
            raise ValueError('Tap is outside the captured Android screen.')
        px,py = min(nw-1,round(x*nw/vw)),min(nh-1,round(y*nh/vh))
        self._run(['shell','input','tap',str(px),str(py)])
        time.sleep(self.PAUSE)

"""Chinese desktop launcher; opening this window never starts mouse actions."""
import ctypes
import json
import math
import os
from pathlib import Path
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from tkinter import filedialog, messagebox, scrolledtext, ttk

from PIL import Image, ImageTk
from input_backend import DEFAULT_ADB, DEFAULT_DEVICE

from app_paths import ROOT


class Launcher:
    def __init__(self, root):
        self.root = root
        self.process = None
        self.stopping = False
        self.messages = queue.Queue()
        self.photo = None
        self.selected = tk.IntVar(value=1)
        self.mode = tk.StringVar(value='完整通关')
        self.backend = tk.StringVar(value='ADB 后台（推荐）')
        self.adb_path = tk.StringVar(value=DEFAULT_ADB)
        self.device = tk.StringVar(value=DEFAULT_DEVICE)
        self.model_weights = tk.StringVar()
        self.model_labels = tk.StringVar()
        self.model_input_size = tk.StringVar(value='640')
        self.hint = tk.StringVar()
        self.delay = tk.StringVar(value='1')
        self.attack_timeout = tk.StringVar(value='15')
        self.battle_timeout = tk.StringVar(value='30')
        self.clear_timeout = tk.StringVar(value='180')
        self.margin = tk.StringVar(value='20')
        self.interval = tk.StringVar(value='2')
        self.status = tk.StringVar(value='就绪 · 尚未启动')
        self.summary = tk.StringVar()
        self.progress = tk.StringVar(value='本轮通关进度：等待识别 / 9 张')
        self.root.title('卡片助手 · 启动面板')
        self.root.geometry('1100x900')
        self.root.minsize(1000, 890)
        self.root.configure(bg='#edf2f6')
        style = ttk.Style()
        style.theme_use('clam')
        style.configure('.', font=('Microsoft YaHei UI', 10))
        style.configure('TFrame', background='#edf2f6')
        style.configure('TLabelframe', background='#edf2f6')
        style.configure('TLabelframe.Label', background='#edf2f6', foreground='#1c3346')
        style.configure('TLabel', background='#edf2f6', foreground='#233747')
        style.configure('TButton', padding=(12, 8))
        style.configure('Primary.TButton', background='#176957', foreground='white')
        style.map('Primary.TButton', background=[('active', '#0f5143')])
        self._build()
        self.selected.trace_add('write', lambda *_: self.update_summary())
        self.mode.trace_add('write', lambda *_: self.update_summary())
        self.backend.trace_add('write',lambda *_: self.update_summary())
        self.update_summary()
        self.root.protocol('WM_DELETE_WINDOW', self.close)
        self.root.after(100, self.poll)

    def _build(self):
        header = tk.Frame(self.root, bg='#173b39', padx=24, pady=12)
        header.pack(fill='x')
        tk.Label(header, text='卡片助手', bg='#173b39', fg='white',
                 font=('Microsoft YaHei UI', 22, 'bold')).pack(anchor='w')
        tk.Label(header, text='先预览识别位置，再启动点击。F8 可随时停止。',
                 bg='#173b39', fg='#c4ded7', font=('Microsoft YaHei UI', 10)).pack(anchor='w', pady=(4, 0))
        footer = ttk.Frame(self.root, padding=(18, 8))
        footer.pack(side='bottom', fill='x')
        actions = ttk.Frame(footer)
        actions.pack(fill='x')
        self.preview_button = ttk.Button(actions, text='预览识别（不点击）', command=lambda: self.launch(False))
        self.preview_button.pack(side='left', padx=(0, 8))
        self.start_button = ttk.Button(actions, text='启动点击', style='Primary.TButton', command=lambda: self.launch(True))
        self.start_button.pack(side='left', padx=(0, 8))
        self.stop_button = ttk.Button(actions, text='停止 · F8', command=self.stop, state='disabled')
        self.stop_button.pack(side='left')
        ttk.Button(actions, text='使用说明', command=lambda: os.startfile(str(ROOT/'使用说明.md'))).pack(side='right')
        ttk.Label(footer, textvariable=self.status).pack(anchor='w', pady=(6, 0))
        body = ttk.Frame(self.root, padding=18)
        body.pack(fill='both', expand=True)
        body.columnconfigure(0, weight=0)
        body.columnconfigure(1, weight=1)
        body.rowconfigure(0, weight=1)
        left = ttk.Frame(body, width=320)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 16))
        right = ttk.Frame(body)
        right.grid(row=0, column=1, sticky='nsew')
        cards = ttk.LabelFrame(left, text='选择本轮卡片', padding=12)
        cards.pack(fill='x')
        self.card_buttons = []
        for i in range(1, 10):
            button = ttk.Radiobutton(cards, text=f'第 {i} 张', variable=self.selected, value=i,
                                     command=self.update_summary)
            button.grid(row=(i-1)//3, column=(i-1)%3, padx=6, pady=4)
            self.card_buttons.append(button)
        options = ttk.LabelFrame(left, text='运行设置', padding=12)
        options.pack(fill='x', pady=12)
        ttk.Label(options, text='功能选择').grid(row=0, column=0, sticky='w', pady=5)
        ttk.Combobox(options, textvariable=self.mode, state='readonly', width=19,
                     values=['完整通关', '按顺序挑战未通关卡片', '只挑战选定卡片', '仅依次点击卡片', '弹窗已打开 → 进攻']).grid(row=0, column=1, padx=(10, 0))
        ttk.Label(options,text='运行方式').grid(row=1,column=0,sticky='w',pady=5)
        ttk.Combobox(options,textvariable=self.backend,state='readonly',width=19,
                     values=['ADB 后台（推荐）','桌面鼠标']).grid(row=1,column=1,padx=(10,0))
        for row, (label, variable) in enumerate([
            ('启动等待 / 秒', self.delay), ('进攻识别超时 / 秒', self.attack_timeout),
            ('战斗步骤超时 / 秒', self.battle_timeout), ('安全区边距 / %', self.margin),
            ('通关等待超时 / 秒', self.clear_timeout),
            ('仅点卡片间隔 / 秒', self.interval)], 2):
            ttk.Label(options, text=label).grid(row=row, column=0, sticky='w', pady=2)
            ttk.Entry(options, textvariable=variable, width=21).grid(row=row, column=1, padx=(10, 0))
        ttk.Label(left, textvariable=self.summary, wraplength=315,
                  justify='left', foreground='#176957').pack(fill='x', pady=(0, 12))
        ttk.Label(left, textvariable=self.hint,
                  wraplength=315, foreground='#606f7b').pack(fill='x')
        ttk.Label(right, textvariable=self.progress, foreground='#176957').pack(anchor='w', pady=(0, 8))
        tabs = ttk.Notebook(right)
        tabs.pack(fill='both', expand=True)
        preview = ttk.Frame(tabs, padding=10)
        logs = ttk.Frame(tabs, padding=10)
        tabs.add(preview, text='  识别预览  ')
        tabs.add(logs, text='  运行日志  ')
        connection = ttk.Frame(tabs,padding=18)
        tabs.add(connection,text='  高级设置  ')
        vision = ttk.LabelFrame(connection,text='识别',padding=12)
        for label,variable,pattern in [('模型文件（可选）',self.model_weights,'*.onnx'),
                                       ('类别文件',self.model_labels,'*.json')]:
            ttk.Label(vision,text=label).pack(anchor='w')
            row = ttk.Frame(vision)
            row.pack(fill='x',pady=(4,12))
            ttk.Entry(row,textvariable=variable).pack(side='left',fill='x',expand=True)
            ttk.Button(row,text='浏览',command=lambda v=variable,p=pattern: self.pick_model_file(v,p)).pack(side='right',padx=(8,0))
        ttk.Label(vision,text='模型输入尺寸').pack(anchor='w')
        ttk.Entry(vision,textvariable=self.model_input_size,width=10).pack(anchor='w',pady=4)
        backend = ttk.LabelFrame(connection,text='后台连接',padding=12)
        backend.pack(fill='x',pady=(0,12))
        ttk.Label(backend,text='ADB 程序路径').pack(anchor='w',pady=(0,5))
        ttk.Entry(backend,textvariable=self.adb_path).pack(fill='x')
        ttk.Label(backend,text='模拟器设备地址').pack(anchor='w',pady=(10,5))
        ttk.Entry(backend,textvariable=self.device).pack(fill='x')
        vision.pack(fill='x')
        self.tabs = tabs
        self.preview_label = ttk.Label(preview, text='点击左侧“预览识别”，检测当前游戏画面。\n也可以选择截图做离线测试。', anchor='center', justify='center')
        self.preview_label.pack(fill='both', expand=True)
        tools = ttk.Frame(preview)
        tools.pack(fill='x', pady=(10, 0))
        self.file_button = ttk.Button(tools, text='选择截图测试', command=self.offline)
        self.file_button.pack(side='left')
        ttk.Button(tools, text='上次失败截图', command=self.open_failure).pack(side='left',padx=6)
        ttk.Button(tools, text='打开结果目录', command=lambda: os.startfile(str(ROOT))).pack(side='right')
        self.log = scrolledtext.ScrolledText(logs, wrap='word', font=('Consolas', 10),
                                           bg='#182833', fg='#d2e5df', state='disabled')
        self.log.pack(fill='both', expand=True)

    def update_summary(self):
        self.hint.set('后台模式可遮挡窗口，不占用鼠标。F8 停止。'
                      if self.backend.get().startswith('ADB') else
                      '桌面模式需在主屏完整显示游戏；运行期间不要移动或缩放游戏窗口。')
        mode, card = self.mode.get(), self.selected.get()
        for button in self.card_buttons:
            button.configure(state='disabled' if mode == '完整通关' else 'normal')
        if mode == '完整通关':
            text = '前8张按“破”字确认；第9张重挑战3次，胜利结算后确认列表刷新，本轮结束。'
        elif mode == '弹窗已打开 → 进攻':
            text = '只点击一次进攻后结束；第九张请从卡片列表启动。'
        elif mode == '仅依次点击卡片':
            text = f'从第 {card} 张依次点至第 9 张；遇到弹窗或页面变化即停止。'
        elif card == 9:
            text = '第九张进攻后退出重挑战 3 次，最终胜利结算并返回后确认列表刷新；不再等待“破”标记。'
        elif mode == '只挑战选定卡片':
            text = f'仅挑战第 {card} 张；已通关则跳过。等待返回列表并确认“破”标记后结束。'
        else:
            text = f'从第 {card} 张挑战至第 9 张，跳过已通关卡片。每张确认列表上的“破”标记后继续下一张。'
        self.summary.set(text)

    def arguments(self, click=False, image=None):
        values = {}
        for name, variable, minimum, maximum in [
            ('delay', self.delay, 0, 300), ('attack-timeout', self.attack_timeout, 1, 600),
            ('battle-timeout', self.battle_timeout, 1, 600), ('margin', self.margin, 10, 44),
            ('clear-timeout', self.clear_timeout, 1, 3600),
            ('interval', self.interval, .5, 60)]:
            try:
                value = float(variable.get())
            except ValueError:
                raise ValueError('等待时间、边距和间隔必须填写数字。')
            if not math.isfinite(value) or not minimum <= value <= maximum:
                raise ValueError(f'{name} 的范围为 {minimum}–{maximum}。')
            values[name] = value/100 if name == 'margin' else value
        card = self.selected.get()
        args = [str(ROOT/'challenge_runner.py'), '--start', str(card), '--output', str(ROOT/'launcher_preview.png')]
        weights_path = self.model_weights.get().strip()
        labels_path = self.model_labels.get().strip()
        if weights_path or labels_path:
            weights, labels = Path(weights_path), Path(labels_path)
            if not weights.is_file() or not labels.is_file():
                raise ValueError('请在“高级设置”中同时选择模型文件和类别文件。')
            size = int(self.model_input_size.get())
            if size <= 0:
                raise ValueError('模型输入尺寸必须大于零。')
            args += ['--yolo-weights',str(weights.resolve()),'--yolo-labels',str(labels.resolve()),
                     '--yolo-size',str(size)]
        if self.backend.get().startswith('ADB'):
            if not image and not Path(self.adb_path.get().strip()).is_file():
                raise ValueError('ADB 程序不存在，请在“高级设置”中检查路径。')
            args += ['--backend','adb','--adb-path',self.adb_path.get().strip(),
                     '--device',self.device.get().strip()]
        if self.mode.get() == '完整通关':
            args += ['--full-clear']
        elif self.mode.get() == '弹窗已打开 → 进攻':
            if card == 9 and click:
                raise ValueError('第九张完整流程需要从卡片列表开始，请选择“按顺序挑战未通关卡片”。')
            args += ['--stage', 'attack']
        elif self.mode.get() == '仅依次点击卡片':
            args += ['--cards-only']
        elif self.mode.get() == '只挑战选定卡片':
            args += ['--count', '1']
        for name, value in values.items():
            args += ['--'+name, str(value)]
        if click:
            args += ['--click']
        if image:
            args += ['--image', str(image)]
        return args

    def pick_model_file(self, variable, pattern):
        path = filedialog.askopenfilename(parent=self.root,filetypes=[('模型文件',pattern)])
        if path:
            variable.set(path)

    def offline(self):
        path = filedialog.askopenfilename(title='选择游戏截图（不会点击）',
                                          filetypes=[('图片', '*.png *.jpg *.jpeg *.bmp')])
        if path:
            self.launch(False, path)

    def open_failure(self):
        path = ROOT/'recognition_failure.png'
        if path.exists():
            os.startfile(str(path))
        else:
            messagebox.showinfo('失败截图', '尚无失败截图。后续识别报错时会自动保存。',parent=self.root)

    def append_log(self, text):
        self.log.configure(state='normal')
        self.log.insert('end', text+'\n')
        self.log.see('end')
        self.log.configure(state='disabled')

    def launch(self, click=False, image=None):
        if self.process is not None:
            return
        try:
            args = self.arguments(click, image)
            frozen = getattr(sys,'frozen',False)
            log_path = ROOT/'worker_console.log'
            executable = Path(sys.executable)
            if executable.name.lower() == 'pythonw.exe':
                executable = executable.with_name('python.exe')
            env = dict(os.environ, PYTHONIOENCODING='utf-8', PYTHONUNBUFFERED='1')
            if frozen:
                log_path.write_text('',encoding='utf-8')
                command = [str(executable),'--worker','--log-file',str(log_path),*args[1:]]
            else:
                command = [str(executable),'-u',*args]
            process = subprocess.Popen(command, cwd=ROOT,
                                       env=env, stdout=subprocess.DEVNULL if frozen else subprocess.PIPE,
                                       stderr=subprocess.DEVNULL if frozen else subprocess.STDOUT,
                                       encoding='utf-8', errors='replace',
                                       creationflags=getattr(subprocess, 'CREATE_NO_WINDOW', 0))
        except (ValueError, OSError) as exc:
            messagebox.showerror('无法启动', str(exc), parent=self.root)
            return
        self.process, self.stopping = process, False
        self.progress.set('本轮通关进度：等待识别 / 9 张')
        for button in (self.start_button, self.preview_button, self.file_button):
            button.configure(state='disabled')
        self.stop_button.configure(state='normal')
        self.status.set('正在运行 · 按 F8 停止' if click else '正在识别 · 本次不会点击')
        self.append_log('\n—— 启动点击 ——' if click else '\n—— 预览识别（不点击）——')
        self.append_log(self.summary.get())
        self.tabs.select(1)

        def read_output():
            stream = log_path.open(encoding='utf-8',errors='replace') if frozen else process.stdout
            try:
                if frozen:
                    while True:
                        line = stream.readline()
                        if line:
                            self.messages.put(('log',line.rstrip()))
                        elif process.poll() is not None:
                            break
                        else:
                            time.sleep(.03)
                else:
                    for line in stream:
                        self.messages.put(('log', line.rstrip()))
                self.messages.put(('done', process.wait()))
            finally:
                stream.close()
        threading.Thread(target=read_output, daemon=True).start()
        if not image and not self.backend.get().startswith('ADB'):
            self.root.iconify()

    def stop(self):
        if self.process is None or self.process.poll() is not None:
            return
        self.stopping = True
        self.status.set('正在停止…')
        self.process.terminate()
        self.append_log('已请求停止。重新运行前，请核对游戏页面及已完成的挑战次数。')

    def show_preview(self):
        path = ROOT/'launcher_preview.png'
        if path.exists():
            with Image.open(path) as source:
                image = source.copy()
            image.thumbnail((620, 440), Image.Resampling.LANCZOS)
            self.photo = ImageTk.PhotoImage(image)
            self.preview_label.configure(image=self.photo, text='')

    def poll(self):
        if os.name == 'nt' and self.process is not None:
            if ctypes.windll.user32.GetAsyncKeyState(0x77) & 0x8000:
                self.stop()
        try:
            while True:
                kind, value = self.messages.get_nowait()
                if kind == 'log':
                    if value.startswith('WORKFLOW '):
                        try:
                            event = json.loads(value[len('WORKFLOW '):])
                            self.progress.set(f"本轮通关进度：{event['completed']} / 9 张 · {event['phase']}")
                            self.append_log(self.progress.get())
                        except (ValueError, KeyError, TypeError):
                            self.append_log(value)
                    else:
                        self.append_log(value)
                elif kind == 'done':
                    self.process = None
                    for button in (self.start_button, self.preview_button, self.file_button):
                        button.configure(state='normal')
                    self.stop_button.configure(state='disabled')
                    self.status.set('已停止 · 请核对当前页面' if self.stopping else
                                    ('本轮结束 · 查看日志了解结果' if value == 0 else '识别失败或运行中断 · 请查看日志'))
                    self.root.deiconify()
                    if value == 0 and not self.stopping:
                        self.show_preview()
                        self.tabs.select(0)
        except queue.Empty:
            pass
        self.root.after(100, self.poll)

    def close(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=2)
            except subprocess.TimeoutExpired:
                self.process.kill()
        self.root.destroy()


def main():
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except (AttributeError, OSError):
        pass
    root = tk.Tk()
    Launcher(root)
    root.mainloop()


if __name__ == '__main__':
    main()

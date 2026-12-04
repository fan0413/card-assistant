# 卡片助手

Windows 桌面工具，用截图识别挑战列表、确认弹窗和奖励结算。支持桌面鼠标及 MuMu 的 ADB 后台操作。

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe launcher_ui.py
```

使用 ADB 时请在高级设置中填入本机模拟器的 ADB 路径和设备地址。可选检测模型通过同一个设置页加载，类别顺序见 `detection_labels.example.json`。先预览确认识别结果，再启动任务。

[使用说明](使用说明.md)包含流程与配置。来源截图作为识别模板和离线验证样本随源码保存。

```powershell
.\.venv\Scripts\python.exe -m unittest discover -p test_workflows.py
```

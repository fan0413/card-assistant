"""Executable entry point with an isolated, non-console worker process."""
import json
import sys
import traceback
from app_paths import ROOT


def self_test():
    import cv2
    import tkinter as tk
    import challenge_runner
    from battle_flow import BattleFlow,TARGETS
    from reward_detector import Settlement,MilestoneReward
    from types import SimpleNamespace
    root = tk.Tk()
    root.withdraw()
    root.update()
    root.destroy()
    reference = challenge_runner.read_image(ROOT/'reference.png')
    boxes,_ = challenge_runner.locate(reference,reference)
    assert not any(challenge_runner.card_statuses(reference,boxes))
    cleared = challenge_runner.read_image(ROOT/'three_cleared_reference.png')
    boxes,_ = challenge_runner.locate(cleared,reference)
    assert challenge_runner.card_statuses(cleared,boxes) == [True]*3+[False]*6
    mouse = SimpleNamespace(failSafeCheck=lambda:None)
    battle = BattleFlow(lambda:None,mouse,challenge_runner.read_image,(1,0,0))
    for name,(filename,_) in TARGETS.items():
        battle.locate(challenge_runner.read_image(ROOT/filename),name)
    for name,cls in [('settlement_reference.png',Settlement),('milestone_reference.png',MilestoneReward)]:
        image = challenge_runner.read_image(ROOT/name)
        cls(image,1).locate(image)
    import pyautogui
    return {'ok':True,'frozen':getattr(sys,'frozen',False),'opencv':cv2.__version__,
            'tk':tk.TkVersion,'mouse_actions':0,'tested':'assets, Tk, card states, four battle controls, both rewards'}


def main():
    if sys.argv[1:2] == ['--yolo-preview']:
        # Windowed executables may have no standard streams for argparse.
        if sys.stderr is None or sys.stdout is None:
            with (ROOT/'yolo_cli.log').open('w',encoding='utf-8') as stream:
                sys.stderr = sys.stdout = stream
                from yolo_detector import run_cli
                return run_cli(sys.argv[2:])
        from yolo_detector import run_cli
        return run_cli(sys.argv[2:])
    if '--self-test' in sys.argv:
        path = ROOT/'self_test.json'
        try:
            result = self_test()
        except Exception:
            result = {'ok':False,'error':traceback.format_exc()}
        path.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
        return 0 if result['ok'] else 1
    if '--worker' in sys.argv:
        args = sys.argv[1:]
        args.remove('--worker')
        index = args.index('--log-file')
        log_path = args[index+1]
        del args[index:index+2]
        with open(log_path,'w',encoding='utf-8',buffering=1) as stream:
            sys.stdout = sys.stderr = stream
            sys.argv = [str(ROOT/'challenge_runner.py'),*args]
            try:
                from challenge_runner import run_cli
                run_cli()
            except SystemExit as exc:
                return int(exc.code or 0)
            except BaseException:
                traceback.print_exc()
                return 1
        return 0
    try:
        from launcher_ui import main as launch
        launch()
    except Exception:
        error = traceback.format_exc()
        (ROOT/'startup_error.log').write_text(error,encoding='utf-8')
        import tkinter.messagebox
        tkinter.messagebox.showerror('启动失败','请查看程序目录中的 startup_error.log。')
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())

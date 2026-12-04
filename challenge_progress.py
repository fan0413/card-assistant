"""Workflow-level progress, separate from recognition and mouse actions."""
import json
from dataclasses import dataclass


@dataclass
class ClearResult:
    states: list
    refreshed: bool = False


class FullClear:
    def __init__(self):
        self.cleared = [False]*9

    def update(self, states, phase, card=None):
        self.cleared = list(states)
        data = {'workflow': '完整通关', 'phase': phase, 'card': card,
                'cleared': self.cleared, 'completed': sum(self.cleared), 'total': 9}
        print('WORKFLOW '+json.dumps(data, ensure_ascii=False), flush=True)

    def finish(self, states, refresh_confirmed=False):
        if not (refresh_confirmed and len(states) == 9 and not any(states)
                and all(self.cleared)):
            self.update(self.cleared, '未确认最终列表刷新，已停止')
            raise ValueError('Final check failed: ninth victory and refreshed list required.')
        self.update([True]*9, '本轮全部通关，列表已刷新')

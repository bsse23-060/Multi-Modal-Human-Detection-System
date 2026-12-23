import ast
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import MagicMock

ROOT = Path(__file__).resolve().parents[1]
source = ast.parse((ROOT/'hci_detection_SaramKhan.py').read_text(encoding='utf-8'))
def namespace(*names):
    selected = [n for n in source.body if isinstance(n, ast.FunctionDef) and n.name in names or isinstance(n, ast.Assign) and any(isinstance(t,ast.Name) and t.id in names for t in n.targets)]
    env = {'cv2':MagicMock(), 'Path':Path}
    exec(compile(ast.Module(body=selected,type_ignores=[]),'hci','exec'),env)
    return env

class CaptureQuality(unittest.TestCase):
    def test_empty_video_releases(self):
        env=namespace('run_loop')
        capture=MagicMock()
        capture.read.return_value=(False,None)
        env['run_loop'](capture,'video',None,MagicMock())
        capture.release.assert_called_once()
        env['cv2'].destroyAllWindows.assert_called_once()
    def test_process_failure_releases(self):
        env=namespace('run_loop')
        capture=MagicMock()
        capture.read.return_value=(True,object())
        with self.assertRaises(RuntimeError):
            env['run_loop'](capture,'webcam',None,MagicMock(side_effect=RuntimeError()))
        capture.release.assert_called_once()
    def test_browser_gesture_parity(self):
        labels=namespace('_GESTURE_LABELS')['_GESTURE_LABELS']
        code="import {classify} from './docs/engine.mjs'; console.log(JSON.stringify(Array.from({length:32},(_,i)=>classify([...i.toString(2).padStart(5,'0')].map(Number)))))"
        js=json.loads(subprocess.check_output(['node','--input-type=module','-e',code],cwd=ROOT,text=True))
        for i,result in enumerate(js):
            expected=labels.get(tuple(map(int,f'{i:05b}')))
            self.assertEqual(result,expected[0] if expected else None)

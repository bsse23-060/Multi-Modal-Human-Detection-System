import ast
import json
from pathlib import Path
import subprocess
import unittest
from unittest.mock import MagicMock
from types import SimpleNamespace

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
    def test_native_finger_count_on_synthetic_landmarks(self):
        env=namespace('count_fingers','_THUMB_TIP','_THUMB_IP','_FINGER_TIPS','_FINGER_PIPS')
        fixtures=[]
        expected_results=[]
        for hand in ('Left','Right'):
            for pattern in range(32):
                expected=tuple(map(int,f'{pattern:05b}'))
                landmarks=[SimpleNamespace(x=.5,y=.5) for _ in range(21)]
                # A deliberately constructed geometry fixture, not camera frames.
                landmarks[env['_THUMB_TIP']].x=.4 if (expected[0] and hand=='Right') or (not expected[0] and hand=='Left') else .6
                for bit,tip,pip in zip(expected[1:],env['_FINGER_TIPS'],env['_FINGER_PIPS']):
                    landmarks[pip].y=.5
                    landmarks[tip].y=.3 if bit else .7
                states,count=env['count_fingers'](SimpleNamespace(landmark=landmarks),hand)
                self.assertEqual(states,expected)
                self.assertEqual(count,sum(expected))
                fixtures.append([hand,[{'x':p.x,'y':p.y} for p in landmarks]])
                expected_results.append([''.join(map(str,states)),count])
        script="""import {inspectFrame} from './docs/engine.mjs';
        import {readFileSync} from 'node:fs';
        const fixtures=JSON.parse(readFileSync(0,'utf8'));
        console.log(JSON.stringify(fixtures.map(([hand,pts])=>{
          const {pattern,count}=inspectFrame(JSON.stringify(pts),hand); return [pattern,count];
        })))"""
        browser=json.loads(subprocess.check_output(['node','--input-type=module','-e',script],
                           cwd=ROOT,input=json.dumps(fixtures),text=True))
        self.assertEqual(browser,expected_results)


    def test_browser_gesture_parity(self):
        labels=namespace('_GESTURE_LABELS')['_GESTURE_LABELS']
        code="import {classify} from './docs/engine.mjs'; console.log(JSON.stringify(Array.from({length:32},(_,i)=>classify([...i.toString(2).padStart(5,'0')].map(Number)))))"
        js=json.loads(subprocess.check_output(['node','--input-type=module','-e',code],cwd=ROOT,text=True))
        for i,result in enumerate(js):
            expected=labels.get(tuple(map(int,f'{i:05b}')))
            self.assertEqual(result,expected[0] if expected else None)

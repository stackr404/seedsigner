"""Runs tests/dot_map_camera_check.py (real numpy + OpenCV) in its own process."""
import importlib.util
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))


@pytest.mark.skipif(importlib.util.find_spec("cv2") is None,
                    reason="OpenCV not installed (pip install opencv-python-headless)")
def test_dot_map_camera_scan_end_to_end():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join([os.path.join(HERE, "..", "src"), env.get("PYTHONPATH", "")])
    run = subprocess.run([sys.executable, os.path.join(HERE, "dot_map_camera_check.py")],
                         capture_output=True, text=True, env=env, timeout=300)
    assert run.returncode == 0, run.stdout + run.stderr
    assert run.stdout.count("OK ") == 11

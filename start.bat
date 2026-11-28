@echo off
cd /d "%~dp0"
python -m pip install --quiet pillow numpy
python -m pip install --quiet mediapipe || echo MediaPipe kunne ikke installeres - automatiske punkter forfra blir ikke tilgjengelig.
python facecreator_gui.py
pause

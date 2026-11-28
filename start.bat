@echo off
cd /d "%~dp0"
python -m pip install --quiet pillow numpy
python facecreator_gui.py
pause

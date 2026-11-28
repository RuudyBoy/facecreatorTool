@echo off
setlocal
cd /d "%~dp0"

rem Finn Python (python eller py-launcheren)
set "PY=python"
where python >nul 2>nul || set "PY=py -3"

rem Egen Python-miljo i verktoymappen (.venv), sa vi ikke roter med system-Python
if not exist ".venv\Scripts\python.exe" (
    echo Lager eget Python-miljo i .venv - forste gang tar dette litt tid ...
    %PY% -m venv .venv
)
if not exist ".venv\Scripts\python.exe" (
    echo Klarte ikke a lage .venv. Prover vanlig Python med --user i stedet.
    %PY% -m pip install --user --quiet pillow numpy
    %PY% -m pip install --user --quiet mediapipe || echo MediaPipe kunne ikke installeres - Auto-punkter blir ikke tilgjengelig.
    %PY% facecreator_gui.py
    pause
    exit /b
)

set "VPY=.venv\Scripts\python.exe"
if not exist ".venv\ok.txt" (
    "%VPY%" -m pip install --quiet --upgrade pip
    "%VPY%" -m pip install --quiet pillow numpy || goto feil
    echo ok> ".venv\ok.txt"
)
"%VPY%" -c "import mediapipe" >nul 2>nul || "%VPY%" -m pip install --quiet mediapipe || echo MediaPipe kunne ikke installeres - Auto-punkter blir ikke tilgjengelig.
"%VPY%" facecreator_gui.py
pause
exit /b

:feil
echo Installasjonen feilet. Slett mappen .venv og prov igjen, eller send feilmeldingen over.
pause

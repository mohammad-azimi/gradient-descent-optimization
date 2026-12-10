@echo off
setlocal
rem Use the project folder when the script is opened from Explorer or another directory.
pushd "%~dp0" || exit /b 1
rem Prefer the project environment so the GUI uses the installed project dependencies.
if exist ".venv\Scripts\python.exe" (
    ".venv\Scripts\python.exe" run_gui.py
) else (
    py -3 run_gui.py
)
rem Preserve the GUI exit status and keep the window open on errors.
set "OPTIMIZER_EXIT=%ERRORLEVEL%"
popd
if not "%OPTIMIZER_EXIT%"=="0" pause
exit /b %OPTIMIZER_EXIT%

@echo off
REM Builds dist\SongRecognizer\SongRecognizer.exe (no Python needed to run it).
REM Run on Windows from this folder:  build_exe.bat
setlocal
cd /d "%~dp0"

set PY=%LOCALAPPDATA%\Programs\Python\Python39\python.exe
if not exist "%PY%" set PY=python

"%PY%" -m pip install -r requirements.txt pyinstaller || goto :fail

if not exist fingerprints.npz (
    echo Building the demo database from samples\songs ...
    "%PY%" main.py build samples\songs --db fingerprints.npz || goto :fail
)

"%PY%" -m PyInstaller --noconfirm --clean --onedir --windowed ^
    --name SongRecognizer --collect-all soundfile gui.py || goto :fail

xcopy /E /I /Y samples dist\SongRecognizer\samples >nul
copy /Y fingerprints.npz dist\SongRecognizer\ >nul
copy /Y README_MILESTONE1.md dist\SongRecognizer\README.txt >nul

echo.
echo Done. Zip the folder dist\SongRecognizer and test it on a clean PC.
exit /b 0

:fail
echo BUILD FAILED
exit /b 1

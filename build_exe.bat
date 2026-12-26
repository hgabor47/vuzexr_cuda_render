@echo off
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo === PyInstaller ellenorzes ===
"%PY%" -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo PyInstaller nincs telepitve a .venv-be. Telepitheted ezzel:
    echo   "%PY%" -m pip install pyinstaller
    exit /b 1
)

echo === EXE forditas (onedir, konzol + UI) ===
"%PY%" -m PyInstaller ^
    --noconfirm ^
    --clean ^
    --onedir ^
    --console ^
    --name vuze_cuda_render ^
    --hidden-import=vuze_ui ^
    --hidden-import=vuze_lens_repair ^
    --hidden-import=yaml ^
    --collect-submodules=torch ^
    vuze_cuda_render.py

if errorlevel 1 (
    echo HIBA: PyInstaller forditas sikertelen.
    exit /b 1
)

if exist "lens_masks" (
    echo === lens_masks masolasa dist\vuze_cuda_render\lens_masks ===
    xcopy /E /I /Y "lens_masks" "dist\vuze_cuda_render\lens_masks" >nul
)

echo.
echo KESZ: dist\vuze_cuda_render\vuze_cuda_render.exe
echo   - Dupla kattintas / argumentum nelkul / --ui=1  -> Grafikus felulet (UI)
echo   - Fajlnev megadasaval / --ui=0                  -> Parancssori mod (CLI)
echo FONTOS: ffmpeg.exe, ffprobe.exe es exiftool.exe legyen a PATH-ban
echo         (vagy masold oket a dist\vuze_cuda_render\ mappaba).
endlocal

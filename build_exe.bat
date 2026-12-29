@echo off
setlocal
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=python"

echo === PyInstaller check ===
"%PY%" -c "import PyInstaller" >nul 2>&1
if errorlevel 1 (
    echo PyInstaller is not installed in .venv. Install with:
    echo   "%PY%" -m pip install pyinstaller
    exit /b 1
)

echo === Locating uv.exe ===
set "UV_EXE="
for /f "delims=" %%I in ('where uv.exe 2^>nul') do (
    if not defined UV_EXE set "UV_EXE=%%I"
)
if not defined UV_EXE if exist "%USERPROFILE%\.local\bin\uv.exe" set "UV_EXE=%USERPROFILE%\.local\bin\uv.exe"
if not defined UV_EXE (
    echo ERROR: uv.exe not found. Install uv first:
    echo   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
    exit /b 1
)
echo   Found: %UV_EXE%

echo === Cleaning old build artifacts ===
if exist "build" rmdir /s /q "build"
if exist "dist\vuze_cuda_render.exe" del /f /q "dist\vuze_cuda_render.exe"
if exist "vuze_cuda_render.spec" del /f /q "vuze_cuda_render.spec"

echo === Building portable single-file EXE (launcher + scripts + uv.exe) ===
"%PY%" -m PyInstaller ^
    --onefile ^
    --console ^
    --noconfirm ^
    --clean ^
    --name vuze_cuda_render ^
    --add-data "vuze_cuda_render.py;payload" ^
    --add-data "vuze_lens_repair.py;payload" ^
    --add-data "vuze_ui.py;payload" ^
    --add-data "vuze_rife.py;payload" ^
    --add-data "vuze_fastdvdnet.py;payload" ^
    --add-data "vuze_upscale.py;payload" ^
    --add-data "vuze_vob.py;payload" ^
    --add-data "vuze_dinov2.py;payload" ^
    --add-data "vuze_video.py;payload" ^
    --add-binary "%UV_EXE%;payload" ^
    --exclude-module torch ^
    --exclude-module numpy ^
    --exclude-module yaml ^
    --exclude-module tkinter ^
    --exclude-module unittest ^
    --exclude-module pydoc ^
    vuze_launcher.py

if errorlevel 1 (
    echo ERROR: PyInstaller build failed.
    exit /b 1
)

echo.
for %%F in ("dist\vuze_cuda_render.exe") do (
    echo BUILD OK: %%~fF ^(%%~zF bytes^)
)
echo   - Double-click / no args / --ui=1  -^> GUI mode
echo   - With files / --ui=0              -^> CLI mode
echo   - --setup / --cpu-runtime          -^> Re-run runtime bootstrap
endlocal

@echo off
setlocal EnableExtensions
chcp 65001 >nul

REM PM2-start-all.bat pasa "nopause" para no bloquear el arranque del resto.
if /I "%~1"=="nopause" set "NO_PAUSE=1"

rem Arranca API-Moderate con PM2 (daemon en segundo plano).

set "ROOT=%~dp0"
set "PM2_APP=API-Moderate"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "HOST=127.0.0.1"
set "PORT=8065"
set "OPENMODERATE_HOST=%HOST%"
set "OPENMODERATE_PORT=%PORT%"

rem PATH al abrir con doble clic (npm / node suelen faltar en Explorer).
set "PATH=%APPDATA%\npm;%ProgramFiles%\nodejs;%ProgramFiles(x86)%\nodejs;%LOCALAPPDATA%\Programs\Python\Python310;%LOCALAPPDATA%\Programs\Python\Python310\Scripts;%LOCALAPPDATA%\Programs\Python\Python311;%LOCALAPPDATA%\Programs\Python\Python311\Scripts;%PATH%"

set "OPENMODERATE_API_KEY="
set "OPENMODERATE_CONFIG=%ROOT%\examples\policy-music-video.yaml"
set "OPENMODERATE_ALLOW_YOUTUBE=true"
set "OPENMODERATE_ALLOW_LOCAL_PATHS=true"
rem Limites de video (sin comentarios en la misma linea: rompen int() en Python)
set "OPENMODERATE_MAX_VIDEO_SECONDS=3600"
set "OPENMODERATE_MAX_VIDEO_BYTES=524288000"
rem OCR opcional (requiere: pip install pytesseract + Tesseract instalado en el PATH)
set "OPENMODERATE_OCR=true"
rem OCR en cada frame de video es muy lento; solo imagenes salvo que lo actives explicito
set "OPENMODERATE_OCR_VIDEO=false"
set "OPENMODERATE_OCR_LANG=spa+eng"
set "PYTHONPATH=%ROOT%\src"

if exist "%ROOT%\.venv\Scripts\activate.bat" (
    call "%ROOT%\.venv\Scripts\activate.bat"
) else if exist "%ROOT%\venv\Scripts\activate.bat" (
    call "%ROOT%\venv\Scripts\activate.bat"
)

for /f "delims=" %%P in ('where python 2^>nul') do (
    set "PYTHON_EXE=%%P"
    goto :found_python
)
echo No se encontro Python en el PATH.
pause
exit /b 1
:found_python
echo Python: %PYTHON_EXE%

set "PM2_CMD="
if exist "%APPDATA%\npm\pm2.cmd" set "PM2_CMD=%APPDATA%\npm\pm2.cmd"
if not defined PM2_CMD for /f "delims=" %%P in ('where pm2 2^>nul') do set "PM2_CMD=%%P" & goto :found_pm2
:found_pm2
if not defined PM2_CMD (
    echo No se encontro PM2. Instala con: npm install -g pm2
    pause
    exit /b 1
)
echo PM2: %PM2_CMD%

"%PYTHON_EXE%" -c "import uvicorn" >nul 2>&1
if errorlevel 1 (
    echo Instalando dependencias...
    "%PYTHON_EXE%" -m pip install -e ".[server,video,youtube]"
    if errorlevel 1 (
        echo Error al instalar dependencias.
        pause
        exit /b 1
    )
)

echo.
echo Deteniendo instancia PM2 anterior (si existe)...
call "%PM2_CMD%" stop "%PM2_APP%" >nul 2>&1
call "%PM2_CMD%" delete "%PM2_APP%" >nul 2>&1
rem Nombre anterior del proceso en PM2
call "%PM2_CMD%" stop openmoderate >nul 2>&1
call "%PM2_CMD%" delete openmoderate >nul 2>&1

echo Liberando puerto %PORT% si quedo un proceso suelto...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /C:":%PORT% " ^| findstr /I LISTENING') do (
    if not "%%a"=="0" (
        echo   Cerrando PID %%a
        taskkill /PID %%a /F >nul 2>&1
    )
)
ping -n 3 127.0.0.1 >nul

echo Iniciando %PM2_APP% en PM2...
set "PYTHON_EXE=%PYTHON_EXE%"
rem No uses "pm2 restart" (deja Python colgado en 8065). Siempre delete + start.
call "%PM2_CMD%" start "%ROOT%\ecosystem.config.cjs" --update-env
if errorlevel 1 (
    echo.
    echo Error al iniciar con PM2. Ultimas lineas del log:
    call "%PM2_CMD%" logs "%PM2_APP%" --lines 15 --nostream
    pause
    exit /b 1
)

call "%PM2_CMD%" save >nul 2>&1

echo.
echo Esperando arranque del API...
set "OK=0"
for /L %%i in (1,1,30) do (
    ping -n 3 127.0.0.1 >nul
    "%SystemRoot%\System32\curl.exe" -sf "http://%HOST%:%PORT%/health" >nul 2>&1
    if not errorlevel 1 set "OK=1" & goto :health_ok
)
:health_ok
if "%OK%"=="1" (
    echo Listo: http://%HOST%:%PORT%/health responde OK.
) else (
    echo El proceso esta en PM2 pero /health aun no responde.
    echo Revisa: pm2 logs %PM2_APP%
    call "%PM2_CMD%" logs "%PM2_APP%" --lines 20 --nostream
)

echo.
echo %PM2_APP% en http://%HOST%:%PORT%
echo   Swagger: http://%HOST%:%PORT%/docs
echo.
call "%PM2_CMD%" status "%PM2_APP%"
echo.
echo PM2: pm2 logs %PM2_APP%  ^|  pm2 stop %PM2_APP%  ^|  pm2 delete %PM2_APP%
echo.
if not defined NO_PAUSE pause

endlocal
exit /b 0
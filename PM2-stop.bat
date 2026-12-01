@echo off
setlocal EnableExtensions
chcp 65001 >nul

REM PM2-stop-all.bat pasa "nopause" para no bloquear el resto.
if /I "%~1"=="nopause" set "NO_PAUSE=1"

rem Elimina API-Moderate de PM2 (para el proceso y lo quita del listado).

set "PM2_APP=API-Moderate"
set "PORT=8065"

set "PATH=%APPDATA%\npm;%ProgramFiles%\nodejs;%ProgramFiles(x86)%\nodejs;%PATH%"

set "PM2_CMD="
if exist "%APPDATA%\npm\pm2.cmd" set "PM2_CMD=%APPDATA%\npm\pm2.cmd"
if not defined PM2_CMD for /f "delims=" %%P in ('where pm2 2^>nul') do set "PM2_CMD=%%P" & goto :found_pm2
:found_pm2
if not defined PM2_CMD (
    echo No se encontro PM2.
    pause
    exit /b 1
)

echo Eliminando %PM2_APP% de PM2...
call "%PM2_CMD%" stop "%PM2_APP%" >nul 2>&1
call "%PM2_CMD%" delete "%PM2_APP%" 2>nul
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /C:":%PORT% " ^| findstr /I LISTENING') do (
    if not "%%a"=="0" taskkill /PID %%a /F >nul 2>&1
)
if errorlevel 1 (
    call "%PM2_CMD%" delete openmoderate >nul 2>&1
)

echo.
call "%PM2_CMD%" status | findstr /I "%PM2_APP%" >nul 2>&1
if errorlevel 1 (
    echo %PM2_APP% ya no esta en PM2.
) else (
    call "%PM2_CMD%" status "%PM2_APP%"
)
echo.
echo Para arrancar de nuevo: PM2-start.bat
echo.
if not defined NO_PAUSE pause

endlocal
exit /b 0
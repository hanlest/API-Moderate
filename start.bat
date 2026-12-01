@echo off
setlocal EnableExtensions
chcp 65001 >nul

rem Levanta el REST API de openmoderate (Swagger en /docs).

set "ROOT=%~dp0"
if "%ROOT:~-1%"=="\" set "ROOT=%ROOT:~0,-1%"
cd /d "%ROOT%"

set "HOST=127.0.0.1"
set "PORT=8065"

rem Sin autenticacion (solo localhost). Ignora OPENMODERATE_API_KEY del sistema.
set "OPENMODERATE_API_KEY="

rem Modelo mas conservador + umbrales para videoclips (ver examples\policy-music-video.yaml).
set "OPENMODERATE_CONFIG=%ROOT%\examples\policy-music-video.yaml"
set "OPENMODERATE_ALLOW_YOUTUBE=true"
set "OPENMODERATE_ALLOW_LOCAL_PATHS=true"
set "OPENMODERATE_OCR=true"
set "OPENMODERATE_OCR_LANG=spa+eng"
set "PYTHONPATH=%ROOT%\src"

if exist "%ROOT%\.venv\Scripts\activate.bat" (
    call "%ROOT%\.venv\Scripts\activate.bat"
) else if exist "%ROOT%\venv\Scripts\activate.bat" (
    call "%ROOT%\venv\Scripts\activate.bat"
)

where python >nul 2>&1
if errorlevel 1 (
    echo No se encontro Python en el PATH.
    echo Instala Python 3.9+ o crea un venv en .venv
    pause
    exit /b 1
)

openmoderate --version >nul 2>&1
if errorlevel 1 (
    echo Instalando el proyecto en modo editable con extras [server]...
    python -m pip install -e ".[server,video,youtube]"
    if errorlevel 1 (
        echo Error al instalar dependencias.
        pause
        exit /b 1
    )
)

python -c "import uvicorn" >nul 2>&1
if errorlevel 1 (
    echo Instalando dependencias del servidor...
    python -m pip install -e ".[server,video,youtube]"
    if errorlevel 1 (
        echo Error al instalar openmoderate[server].
        pause
        exit /b 1
    )
)

echo Liberando puerto %PORT% si ya hay un servidor...
for /f "tokens=5" %%a in ('netstat -ano ^| findstr /C:":%PORT% " ^| findstr /I LISTENING') do (
    if not "%%a"=="0" (
        echo   Cerrando proceso PID %%a
        taskkill /PID %%a /F >nul 2>&1
    )
)
timeout /t 2 /nobreak >nul

echo.
echo Iniciando openmoderate en http://%HOST%:%PORT%
echo   Salud:     http://%HOST%:%PORT%/health
echo   Swagger:   http://%HOST%:%PORT%/docs
echo   OpenAPI:   http://%HOST%:%PORT%/openapi.json
echo.
echo Modo desarrollo: sin X-API-Key ^(solo %HOST%^).
echo Politica: examples\policy-music-video.yaml ^(preset balanced^).
echo Imagen: POST /v1/moderate/image ^(subir archivo^) o /v1/moderate/image/local con ruta
echo Video por defecto: fps=1, min_frames=3 en POST /v1/moderate/video
echo YouTube: POST /v1/moderate/video/youtube?url=https://youtu.be/...
echo Ctrl+C para detener.
echo.

python -m uvicorn openmoderate.server.app:app --host %HOST% --port %PORT%
set "EXIT_CODE=%ERRORLEVEL%"

if not "%EXIT_CODE%"=="0" (
    echo.
    echo El servidor termino con codigo %EXIT_CODE%.
    pause
)

exit /b %EXIT_CODE%
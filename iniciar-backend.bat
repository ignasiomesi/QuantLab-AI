@echo off
cd /d "%~dp0backend"
if not exist ".venv\Scripts\python.exe" (
  echo [1/3] Creando entorno Python 3.12...
  pymanager exec -V:3.12 -m venv .venv || goto error
)
echo [2/3] Comprobando librerias...
".venv\Scripts\python.exe" -c "import fastapi, uvicorn" >nul 2>nul
if errorlevel 1 (
  ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
)
echo [3/3] Iniciando motor en http://127.0.0.1:8000
".venv\Scripts\python.exe" -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
goto end
:error
echo.
echo Error iniciando backend. Verifica Python 3.12 y las dependencias.
:end
pause

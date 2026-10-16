@echo off
cd /d "%~dp0backend"
if not exist "data\prices.csv" (
  echo ERROR: Falta backend\data\prices.csv
  echo Consulta backend\data\README.md para importar cotizaciones historicas.
  pause
  exit /b 1
)
set AI_INVEST_MARKET_MODE=HISTORICAL_CSV
if not exist ".venv\Scripts\python.exe" (
  echo Creando entorno Python 3.12...
  pymanager exec -V:3.12 -m venv .venv || goto error
)
".venv\Scripts\python.exe" -c "import fastapi, uvicorn" >nul 2>nul
if errorlevel 1 ".venv\Scripts\python.exe" -m pip install -r requirements.txt || goto error
".venv\Scripts\python.exe" -m uvicorn main:app --reload --host 127.0.0.1 --port 8000
goto end
:error
echo Error iniciando el modo historico.
:end
pause

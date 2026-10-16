@echo off
cd /d "%~dp0frontend"
if not exist "node_modules\next" (
  echo [1/2] Instalando dependencias Next.js...
  call npm install || goto error
)
echo [2/2] Iniciando panel en http://localhost:3000
echo Mantener esta ventana abierta.
call npm run dev
goto end
:error
echo.
echo Error iniciando frontend. Verifica que Node.js y npm esten instalados.
:end
pause

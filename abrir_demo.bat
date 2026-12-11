@echo off
chcp 65001 >nul
setlocal
title Demo ORBE Research
cd /d "%~dp0"

echo.
echo  Demo ORBE Research: ¿Dónde está el perro?
echo.

rem El entorno de Python va fuera de esta carpeta para que Drive no lo sincronice.
if not defined ORBE_VENV set "ORBE_VENV=%LOCALAPPDATA%\ORBE_Research\venv"
set "PYV=%ORBE_VENV%\Scripts\python.exe"
if exist "%PYV%" goto revisar

rem Python 3.10 a 3.13; la demo se probó con 3.12.
set "PY="
for %%v in (3.12 3.13 3.11 3.10) do if not defined PY py -%%v -c "" <nul >nul 2>&1 && set "PY=py -%%v"
if not defined PY python -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 13))" <nul >nul 2>&1 && set "PY=python"
if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python312\python.exe" set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if defined PY goto crear

echo  No se encontró Python 3.12 en este computador.
where winget >nul 2>&1 || goto sin_python
choice /C SN /M " ¿Instalarlo ahora? Tarda un par de minutos"
if errorlevel 2 goto sin_python
winget install -e --id Python.Python.3.12 --scope user --accept-package-agreements --accept-source-agreements
set "PY="%LOCALAPPDATA%\Programs\Python\Python312\python.exe""
if exist %PY% goto crear

:sin_python
echo.
echo  Instale Python 3.12 desde la página que se va a abrir, con la casilla
echo  "Add python.exe to PATH" marcada, y vuelva a abrir este archivo.
start "" https://www.python.org/downloads/release/python-31210/
goto fin

:crear
echo  Preparando Python para la demo. Solo pasa la primera vez.
%PY% -m venv "%ORBE_VENV%" || goto error

:revisar
"%PYV%" -c "import streamlit, torch, torchvision, cv2, albumentations, yaml, PIL" >nul 2>&1 && goto abrir
echo  Instalando las librerías de la demo. Solo pasa la primera vez:
echo  necesita internet y tarda entre 5 y 15 minutos.
echo.
findstr /R /I /C:"^numpy" /C:"^opencv" /C:"^albumentations" /C:"^torch" /C:"^PyYAML" /C:"^pillow" /C:"^streamlit" requirements.txt > "%TEMP%\orbe_demo_requisitos.txt"
"%PYV%" -m pip install --disable-pip-version-check -r "%TEMP%\orbe_demo_requisitos.txt" || goto error

:abrir
rem Responde por adelantado la pregunta del correo que Streamlit hace la primera vez.
if exist "%USERPROFILE%\.streamlit\credentials.toml" goto lanzar
mkdir "%USERPROFILE%\.streamlit" 2>nul
(echo [general]& echo email = "")> "%USERPROFILE%\.streamlit\credentials.toml"

:lanzar
echo.
echo  La demo se abre en el navegador. La primera foto tarda unos segundos.
echo  Para cerrarla, cierre esta ventana.
echo.
"%PYV%" -m streamlit run demo\app.py
goto fin

:error
echo.
echo  Algo falló. Revise que haya internet y vuelva a abrir este archivo.
echo  Si sigue fallando, borre la carpeta "%ORBE_VENV%" y pruebe otra vez.

:fin
echo.
pause

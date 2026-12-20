@echo off
rem FabricGuard El Silgisi. Isaret parmagi = imlec, isaret + orta parmak = silgi.
cd /d "%~dp0"
set "PYTHONUTF8=1"
set "BASE=%LOCALAPPDATA%\Programs\Python\Python312\python.exe"
if not exist "%BASE%" set "BASE=py -3.12"

rem 1) YOLO ortami: once projenin kendi .venv klasoru, yoksa FabricGuard (whitestar) ortami, yoksa yeni kurulum
set "PY=%~dp0.venv\Scripts\python.exe"
if not exist "%PY%" if exist "%~dp0..\whitestar\.venv\Scripts\python.exe" set "PY=%~dp0..\whitestar\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo Ilk calistirma: YOLO icin ortam kuruluyor, birkac dakika surer...
  %BASE% -m venv .venv
  ".venv\Scripts\python.exe" -m pip install --disable-pip-version-check -r requirements.txt
  set "PY=%~dp0.venv\Scripts\python.exe"
)

rem 2) El modeli ortami: MediaPipe ayri ortamda calisir (fabricguard-2 icinde kuruluysa o kullanilir)
if not exist ".venv_el\Scripts\python.exe" if exist "%~dp0..\fabricguard-2\.venv_el\Scripts\python.exe" set "EL_PY=%~dp0..\fabricguard-2\.venv_el\Scripts\python.exe"
if not defined EL_PY if not exist ".venv_el\Scripts\python.exe" (
  echo Ilk calistirma: el modeli icin MediaPipe kuruluyor, yaklasik 200 MB...
  %BASE% -m venv .venv_el
  ".venv_el\Scripts\python.exe" -m pip install --disable-pip-version-check mediapipe==0.10.21
)

echo Baslatiliyor...
"%PY%" el_silgi.py %*
if errorlevel 1 pause

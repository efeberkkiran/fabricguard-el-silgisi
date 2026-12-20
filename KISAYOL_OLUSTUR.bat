@echo off
rem Masaustune "FabricGuard El Silgisi" kisayolu olusturur (simgeli, cift tiklayinca acilir).
cd /d "%~dp0"
powershell -NoProfile -ExecutionPolicy Bypass -Command ^
  "$k = (New-Object -ComObject WScript.Shell).CreateShortcut([Environment]::GetFolderPath('Desktop') + '\FabricGuard El Silgisi.lnk');" ^
  "$k.TargetPath = '%~dp0EL_SILGI.bat'; $k.WorkingDirectory = '%~dp0'; $k.IconLocation = '%~dp0docs\ikon.ico';" ^
  "$k.WindowStyle = 7; $k.Description = 'YOLO ve el modeliyle kamerada leke silme'; $k.Save()"
echo Masaustune "FabricGuard El Silgisi" kisayolu eklendi.
pause

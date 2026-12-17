@echo off
setlocal
wsl.exe -d Ubuntu-24.04 --cd "%~dp0." --exec bash ./lab.sh %*
exit /b %errorlevel%

@echo off
rem Same as run.bat but uses the PaddleOCR env (.venv-paddle).  e.g.  runp cli ocr
setlocal
set "GUI_AGENT_VENV=.venv-paddle"
call "%~dp0run.bat" %*

@echo off
rem Run anything with the project's .venv Python - no need to activate first.
rem Works from any folder:  "E:\PTA project\gui_agent\run.bat" test
rem
rem   run test                         unit tests (pytest)
rem   run desktop                      real mouse/screen tests (hands off the mouse!)
rem   run bench                        perception speed (NFR-102)
rem   run check hover-check            pointer-precision check
rem   run check type-check             exact text-input check (Notepad)
rem   run check hotkey-check           hotkeys + safety interception check
rem   run check action-check           clicks / drags / wheel verified (FR-101)
rem   run integration [--repeat 3]     perception <-> action integration test
rem   run vlm-check --app Notepad      local model: does it point at the right control?
rem   run agent open Notepad and type hello   the agent: any natural-language task (really acts)
rem   run agent                        interactive: type tasks one after another, say if each worked
rem   run eval [--repeat 3]            DEBUG evaluation: evals/tasks.yaml, ground truth, history
rem   run accept                       ACCEPTANCE: evals/accept.yaml, 20 fixed tasks x 3, committed code only
rem   run explain runs\session_...    what each step saw / clicked (scripts\explain_session.py)
rem   run cli som --app Notepad       numbered marks the model will see (Set-of-Marks)
rem   run cli ocr                      python -m gui_agent.cli ...
rem   run scripts\check_env.py         any script / python arguments
rem
rem Set GUI_AGENT_VENV to use another env, e.g.:  set GUI_AGENT_VENV=.venv-paddle
setlocal
set "ROOT=%~dp0"
if not defined GUI_AGENT_VENV set "GUI_AGENT_VENV=.venv"
set "PY=%ROOT%%GUI_AGENT_VENV%\Scripts\python.exe"
if not exist "%PY%" (
    echo [run.bat] "%PY%" not found. Create it first:  py -3.13 -m venv %GUI_AGENT_VENV%
    exit /b 1
)
if "%~1"=="" (
    echo.
    echo run.bat is used from a cmd window, with a command after it, e.g.:
    echo     run test
    echo     run desktop
    echo     run check hover-check --process explorer.exe
    echo     run cli ocr
    echo     run scripts\check_env.py
    echo Open cmd, cd /d "%ROOT%" and type one of the commands above.
    echo.
    pause
    exit /b 1
)
pushd "%ROOT%"
set "CMD=%~1"
rem Everything after the first word, passed through VERBATIM (cmd would split "2,10,20" at commas
rem if we used %2 %3 ...). Removes the text up to and including the first argument.
set "ARGS=%*"
if defined ARGS call set "ARGS=%%ARGS:*%~1=%%"
if /i "%CMD%"=="test"    ( "%PY%" -m pytest %ARGS% & goto end )
if /i "%CMD%"=="desktop" ( "%PY%" -m pytest -m desktop tests\integration %ARGS% & goto end )
if /i "%CMD%"=="bench"   ( "%PY%" -m gui_agent.cli bench %ARGS% & goto end )
if /i "%CMD%"=="cli"     ( "%PY%" -m gui_agent.cli %ARGS% & goto end )
if /i "%CMD%"=="check"   ( "%PY%" scripts\action_checks.py %ARGS% & goto end )
if /i "%CMD%"=="integration" ( "%PY%" scripts\integration_test.py %ARGS% & goto end )
if /i "%CMD%"=="vlm-check" ( "%PY%" scripts\vlm_check.py %ARGS% & goto end )
if /i "%CMD%"=="agent"   ( "%PY%" -m gui_agent.cli agent %ARGS% & goto end )
if /i "%CMD%"=="eval"    ( "%PY%" evals\run_eval.py %ARGS% & goto end )
if /i "%CMD%"=="accept"  ( "%PY%" evals\run_eval.py --accept %ARGS% & goto end )
if /i "%CMD%"=="explain" ( "%PY%" scripts\explain_session.py %ARGS% & goto end )
"%PY%" %*
:end
set "EC=%ERRORLEVEL%"
popd
exit /b %EC%

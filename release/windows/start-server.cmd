@echo off
setlocal
rem The OpenAI / Anthropic-compatible server and a chat page on http://127.0.0.1:8080, and the new interface on
rem http://127.0.0.1:8791 (node\node.exe runs it beside the server, attached to it; STRATA_APP_UI=0 leaves it out).
rem strata-nvfp4 0.2.15-nvfp4.8: which model - the one prepare-model.cmd prepared last, or the one named here:
rem   start-server.cmd flash-next | venus | qwen4 | qwen4-uncensored | nano | nano-uncensored   (--pick asks; tools\bundle_start.py)
rem Paths and engine flags: config\strata-*.json. Other arguments go to serve.server (e.g. --port 9000).
cd /d "%~dp0"
if exist models\qwen-nvfp4-gptq\pack\experts.bin.sha256 goto :serve
if exist models\venus-nvfp4-gptq\pack\experts.bin.sha256 goto :serve
if exist models\qwen4-geode-q4i\pack\experts.bin.sha256 goto :serve
if exist models\mistral-5-nano\Mistral-5-Nano-Preview-MXFP4.basalt.sha256 goto :serve
if exist models\pack\experts.bin if exist config\strata-nvfp4.json goto :orca
echo The model is not prepared yet: run prepare-model.cmd first.
exit /b 1

:orca
rem a bundle from before 0.1.41-nvfp4.5 converted orca-nvfp4: it keeps working with its own config
echo Note: this folder has orca-nvfp4, which this fork withdrew in 0.1.41-nvfp4.5 - as an agent it did much worse
echo than the original Qwen. It keeps working. prepare-model.cmd downloads the replacement, the original Qwen with a
echo censorship switch, and this script then starts that one instead.
call :venv || exit /b 1
if not defined STRATA_APP_UI set "STRATA_APP_UI=1"
"%PY%" -m serve.server --engine strata --config config\strata-nvfp4.json --port 8080 %*
exit /b %errorlevel%

:serve
call :venv || exit /b 1
rem the new interface: the server starts it once the model is ready and ends it when it stops (serve/app_ui.py)
if not defined STRATA_APP_UI set "STRATA_APP_UI=1"
"%PY%" tools\bundle_start.py %*
exit /b %errorlevel%

:venv
set "PY=.venv-serve\Scripts\python.exe"
if not exist "%PY%" (
  echo Creating .venv-serve ...
  python -m venv .venv-serve || exit /b 1
  "%PY%" -m pip install --quiet -r requirements-serve.txt || exit /b 1
)
exit /b 0

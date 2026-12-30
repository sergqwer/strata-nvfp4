@echo off
setlocal
rem Downloads a model ready-made into models\ - asked which, or named:
rem   prepare-model.cmd flash-next        Qwen3.8-Flash-Next 125B, every expert NVFP4 by this fork's GPTQ
rem                                       (Maximilian228/Qwen3.8-Flash-Next-NVFP4-GPTQ-Strata) + the image encoder, ~130 GB
rem   prepare-model.cmd venus             Agent-Venus-125BA6B, inclusionAI's agentic fine-tune of Flash-Next, the same way
rem                                       (Maximilian228/Agent-Venus-125BA6B-NVFP4-GPTQ-Strata), ~130 GB, 78 GB beside
rem                                       Flash-Next (they share the n-gram table)
rem   prepare-model.cmd qwen4             Qwen4-35B-A3B with Geode's q4i GPTQ pack
rem                                       (Maximilian228/Geode-Qwen4-35B-A3B-q4i-Strata), ~44 GB; the run config is made
rem                                       for this PC's card and RAM (tools\bundle_model.py --plan shows it)
rem   prepare-model.cmd qwen4-uncensored  the same files, Geode's refusal mask on by default
rem   prepare-model.cmd nano              Mistral 5 Nano 95B Preview (jesdga/Mistral-5-Nano-Basalt), 59 GB; GeForce RTX 50 only
rem   prepare-model.cmd nano-uncensored   the same files, this fork's refusal mask on by default
rem Every file is checked against its SHA-256 at the revision model-files*.json pins; nothing is converted. Needs
rem Python 3.11+ on PATH. A stopped run resumes: start it again. --check only says what is there. On a card like the
rem RTX 5090 it also prepares the DFlash2 drafter (fetched from its maker and packed here once); elsewhere the
rem model's MTP layer drafts.
cd /d "%~dp0"
set "PY=.venv-model\Scripts\python.exe"
set "HF_XET_HIGH_PERFORMANCE=1"
set "PYTHONUTF8=1"

if not exist "%PY%" (
  echo Creating .venv-model and installing huggingface_hub ...
  python -m venv .venv-model || goto :fail
  "%PY%" -m pip install --quiet --upgrade pip
)
rem every run: an older .venv-model gets what a newer release added (numpy, for the DFlash2 drafter)
"%PY%" -m pip install --quiet -r requirements-model.txt || goto :fail

"%PY%" tools\bundle_model.py %* || goto :fail
echo.
echo Done. Start the model with start-server.cmd.
exit /b 0

:fail
echo.
echo FAILED - see the messages above. Run prepare-model.cmd again to resume.
exit /b 1

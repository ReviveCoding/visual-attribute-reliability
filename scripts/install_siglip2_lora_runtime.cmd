@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
if not defined VAR_OUTPUT_ROOT set "VAR_OUTPUT_ROOT=%USERPROFILE%\ML_Outputs\Amazon07_fashionpedia-attribute-reliability"
if not defined VAR_MODEL_CACHE set "VAR_MODEL_CACHE=%USERPROFILE%\ML_Cache\huggingface"
if not exist "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\." mkdir "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight" || exit /b 1
set PYTHONUTF8=1

"%CD%\.venv\Scripts\python.exe" -m pip install --isolated --no-input --disable-pip-version-check -r "%CD%\requirements-siglip2-lora.txt" ^
  1>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\install_peft.stdout.log" ^
  2>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\install_peft.stderr.log"

if errorlevel 1 exit /b %ERRORLEVEL%

"%CD%\.venv\Scripts\python.exe" -m pip check ^
  1>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\pip_check.stdout.log" ^
  2>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\pip_check.stderr.log"

if errorlevel 1 exit /b %ERRORLEVEL%

"%CD%\.venv\Scripts\python.exe" -m pip freeze > "%CD%\requirements-siglip2-lora.lock.txt"

exit /b %ERRORLEVEL%
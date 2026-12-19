@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
if not defined VAR_OUTPUT_ROOT set "VAR_OUTPUT_ROOT=%USERPROFILE%\ML_Outputs\Amazon07_fashionpedia-attribute-reliability"
if not defined VAR_MODEL_CACHE set "VAR_MODEL_CACHE=%USERPROFILE%\ML_Cache\huggingface"
if not exist "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_target_audit\." mkdir "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_target_audit" || exit /b 1
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_DISABLE_PROGRESS_BARS=1

"%CD%\.venv\Scripts\python.exe" -u "%CD%\scripts\audit_siglip2_vision_lora_targets.py" ^
  --model-id "google/siglip2-base-patch16-224" ^
  --cache-dir "%VAR_MODEL_CACHE%" ^
  --output-json "%VAR_OUTPUT_ROOT%\siglip2_vision_lora_target_audit.json" ^
  1>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_target_audit\siglip2_vision_lora_target_audit.stdout.log" ^
  2>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_target_audit\siglip2_vision_lora_target_audit.stderr.log"

exit /b %ERRORLEVEL%
@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
if not defined VAR_OUTPUT_ROOT set "VAR_OUTPUT_ROOT=%USERPROFILE%\ML_Outputs\Amazon07_fashionpedia-attribute-reliability"
if not defined VAR_MODEL_CACHE set "VAR_MODEL_CACHE=%USERPROFILE%\ML_Cache\huggingface"
if not exist "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\." mkdir "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight" || exit /b 1
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_DISABLE_PROGRESS_BARS=1

"%CD%\.venv\Scripts\python.exe" -u "%CD%\scripts\preflight_siglip2_lora_matched_head.py" ^
  --train-manifest "%VAR_OUTPUT_ROOT%\manifests\fashionpedia_neckline_attribute_v1b_group_stratified\train_manifest.csv" ^
  --hog-config "%CD%\configs\hog_neckline_baseline_v1.json" ^
  --target-audit-json "%VAR_OUTPUT_ROOT%\siglip2_vision_lora_target_audit.json" ^
  --config "%CD%\configs\siglip2_lora_matched_head_v1.json" ^
  --model-id "google/siglip2-base-patch16-224" ^
  --cache-dir "%VAR_MODEL_CACHE%" ^
  --output-json "%VAR_OUTPUT_ROOT%\siglip2_lora_matched_head_preflight.json" ^
  1>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\lora_matched_head_preflight.stdout.log" ^
  2>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_preflight\lora_matched_head_preflight.stderr.log"

exit /b %ERRORLEVEL%
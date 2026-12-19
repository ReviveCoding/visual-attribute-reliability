@echo off
setlocal DisableDelayedExpansion
cd /d "%~dp0.." || exit /b 1
if not defined VAR_OUTPUT_ROOT set "VAR_OUTPUT_ROOT=%USERPROFILE%\ML_Outputs\Amazon07_fashionpedia-attribute-reliability"
if not defined VAR_MODEL_CACHE set "VAR_MODEL_CACHE=%USERPROFILE%\ML_Cache\huggingface"
if not exist "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_development\." mkdir "%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_development" || exit /b 1
set PYTHONUTF8=1
set HF_HUB_DISABLE_SYMLINKS_WARNING=1
set HF_HUB_DISABLE_PROGRESS_BARS=1

"%CD%\.venv\Scripts\python.exe" -u "%CD%\scripts\run_siglip2_lora_matched_head_development.py" ^
  --train-manifest "%VAR_OUTPUT_ROOT%\manifests\fashionpedia_neckline_attribute_v1b_group_stratified\train_manifest.csv" ^
  --dev-manifest "%VAR_OUTPUT_ROOT%\manifests\fashionpedia_neckline_attribute_v1b_group_stratified\dev_manifest.csv" ^
  --manifest-summary "%VAR_OUTPUT_ROOT%\manifests\fashionpedia_neckline_attribute_v1b_group_stratified\manifest_summary.json" ^
  --hog-config "%CD%\configs\hog_neckline_baseline_v1.json" ^
  --lora-audit-json "%VAR_OUTPUT_ROOT%\siglip2_vision_lora_target_audit.json" ^
  --lora-preflight-json "%VAR_OUTPUT_ROOT%\siglip2_lora_matched_head_preflight.json" ^
  --config "%CD%\configs\siglip2_lora_matched_head_development_v1.json" ^
  --model-id "google/siglip2-base-patch16-224" ^
  --cache-dir "%VAR_MODEL_CACHE%" ^
  --run-dir "%VAR_OUTPUT_ROOT%\runs\siglip2_lora_matched_head_development_v1_20260701T193221" ^
  1>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_development\20260701T193221_siglip2_lora_matched_head_development.stdout.log" ^
  2>"%VAR_OUTPUT_ROOT%\logs\siglip2_lora_matched_head_development\20260701T193221_siglip2_lora_matched_head_development.stderr.log"

exit /b %ERRORLEVEL%
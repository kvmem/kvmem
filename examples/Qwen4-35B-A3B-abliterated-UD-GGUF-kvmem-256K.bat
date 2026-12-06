@echo off
setlocal
title KVMem PolyStrata - SC117 Qwen4-35B-A3B - Port 8000

REM KVMem PolyStrata - SC117 Qwen4-35B-A3B-abliterated-UD
REM Quality preset for 12GB GPU (RTX 3060)
REM 2026-12-06

REM GPU1 (RTX 3060 12GB) - entire GPU for PolyStrata
REM GPU0 reserved for embedding model

set KVMEM_ROOT=F:\ai_system\kvmem-polystrata
set MODEL=F:\ai_models\SC117-Qwen4-35B-A3B-abliterated-UD-GGUF\Qwen4-35B-A3B-engram-BF16.gguf_file
set TEMPLATE=F:\ai_models\SC117-Qwen4-35B-A3B-abliterated-UD-GGUF\Qwen4-35B-A3B-abliterated-chat_template.jinja
set LOG=F:\ai_system\Qwen4-35B-A3B-abliterated-UD-GGUF-kvmem.log

rem Clean orphaned spill files from previous sessions
if exist H:\kvmem-disk (
  for %%f in (H:\kvmem-disk\kvmem-spill-*.tmp) do (
    tasklist /fi "IMAGENAME eq strata-poly.exe" 2>nul | find /i "strata-poly.exe" >nul || del /q /f "%%f" 2>nul
  )
)

"%KVMEM_ROOT%\runtime\python\python.exe" "%KVMEM_ROOT%\tools\polystrata\server.py" ^
  --source "%KVMEM_ROOT%\backends\polystrata" ^
  --worker "%KVMEM_ROOT%\workers\polystrata\strata-poly.exe" ^
  --model "%MODEL%" ^
  --chat-template-file "%TEMPLATE%" ^
  --gpu GPU-9062b95f-6e62-b414-9222-5b63b2cac7ce ^
  --backend cuda ^
  --host 127.0.0.1 ^
  --port 8000 ^
  --context 262144 ^
  --budget 73728 ^
  --reserve 16384 ^
  --kv-type q8_0 ^
  --vram-reserve-mib 256 ^
  --sampling-temperature 1.0 ^
  --sampling-top-p 0.95 ^
  --sampling-top-k 20 ^
  --sampling-min-p 0.0 ^
  --sampling-repetition-penalty 1.0 ^
  --draft-method mtp ^
  --mtp-drafts 3 ^
  --thinking-mode on ^
  --reasoning-effort xhigh ^
  --sample-thinking ^
  --vision-worker "%KVMEM_ROOT%\workers\polystrata\strata-vision.exe" ^
  --mmproj F:\ai_models\SC117-Qwen4-35B-A3B-abliterated-UD-GGUF\mmproj-BF16.gguf ^
  --model-alias sc117-qwen4-35b-a3b ^
  --disk-path H:\kvmem-disk ^
  --disk-mib 8192 ^
  --history-reuse ^
  --retained-sessions 16 ^
  -- ^
  --elastic-experts-headroom ^
  --elastic-headroom-mib 128 ^
  --elastic-physical-reserve-mib 512 ^
  --ple-io direct

endlocal
pause

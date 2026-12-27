#Requires -Version 5.1
[CmdletBinding(PositionalBinding=$false)]
param(
    [ValidateSet('mic', 'chat', 'mcp', 'check', 'doctor')][string]$Mode = 'mic',
    [ValidateRange(1, 65535)][int]$Port = 18200,
    [Alias('Host')][string]$ListenHost = '127.0.0.1',
    [switch]$ConfirmGate,
    [switch]$NoConfirmGate,
    [switch]$AppendOnlyHistory,
    [switch]$NoAppendOnlyHistory,
    [ValidateSet('zh-CN', 'en')][string]$Language = 'zh-CN',
    [switch]$DryRun,
    [switch]$NonInteractive
)
$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest

$root = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$kvdiveDir = Join-Path $root 'tools\kvdive'
$kvdiveExe = Join-Path $kvdiveDir 'kv-dive.exe'
$audioDir = Join-Path $kvdiveDir 'audio'
$bundledPython = Join-Path $root 'runtime\python\python.exe'
$installerScript = Join-Path $root 'scripts\install-skydive-voice.py'

$en = $Language -eq 'en'
function Msg([string]$zh, [string]$enText) {
    if ($en) { return $enText }
    return $zh
}

# Resolve target host (normalize 0.0.0.0/localhost to 127.0.0.1 for local client URL).
$targetHost = if ([string]::IsNullOrWhiteSpace($ListenHost)) { '127.0.0.1' } else { $ListenHost.Trim() }
if ($targetHost -eq '0.0.0.0' -or $targetHost -ieq 'localhost') { $targetHost = '127.0.0.1' }
$kvmemUrl = "http://${targetHost}:${Port}"

# Default ConfirmGate = true for safety; -NoConfirmGate or -ConfirmGate:$false opts out.
$effectiveConfirmGate = $true
if ($NoConfirmGate) {
    $effectiveConfirmGate = $false
} elseif ($PSBoundParameters.ContainsKey('ConfirmGate')) {
    $effectiveConfirmGate = [bool]$ConfirmGate
}

# Default AppendOnlyHistory = true (honors skydive-prefs.json / DIVE_APPEND_ONLY_HISTORY env / CLI flags; safely ignored by v0.2.0+ Co-Design v2 auto-scaling).
$effectiveAppendOnly = $true
$prefsPath = Join-Path $root 'build\local-console\skydive-prefs.json'
if (Test-Path -LiteralPath $prefsPath -PathType Leaf) {
    try {
        $prefsObj = Get-Content -LiteralPath $prefsPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($prefsObj.PSObject.Properties['appendOnlyHistory'] -and $prefsObj.appendOnlyHistory -is [bool]) {
            $effectiveAppendOnly = [bool]$prefsObj.appendOnlyHistory
        }
    } catch { }
}
if ($env:DIVE_APPEND_ONLY_HISTORY -and -not [string]::IsNullOrWhiteSpace($env:DIVE_APPEND_ONLY_HISTORY)) {
    $effectiveAppendOnly = $env:DIVE_APPEND_ONLY_HISTORY.Trim() -notin @('0', 'false', 'off', 'no')
}
if ($NoAppendOnlyHistory) {
    $effectiveAppendOnly = $false
} elseif ($PSBoundParameters.ContainsKey('AppendOnlyHistory')) {
    $effectiveAppendOnly = [bool]$AppendOnlyHistory
}

# Resolve settings path: env override -> <pkg>\data\KV-Dive.settings.json -> existing %LOCALAPPDATA%\KV-Dive.settings.json -> <pkg>\data\KV-Dive.settings.json
$pkgSettings = Join-Path $root 'data\KV-Dive.settings.json'
$localSettings = if ($env:LOCALAPPDATA) { Join-Path $env:LOCALAPPDATA 'KV-Dive.settings.json' } else { '' }
if ($env:KVDIVE_SETTINGS -and -not [string]::IsNullOrWhiteSpace($env:KVDIVE_SETTINGS)) {
    $settingsPath = $env:KVDIVE_SETTINGS.Trim()
} elseif (Test-Path -LiteralPath $pkgSettings -PathType Leaf) {
    $settingsPath = $pkgSettings
} elseif ($localSettings -and (Test-Path -LiteralPath $localSettings -PathType Leaf)) {
    $settingsPath = $localSettings
} else {
    $settingsPath = $pkgSettings
}

# Resolve Python interpreter for DIVE_PYTHON and voice installer.
$pythonExe = $bundledPython
if (!(Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
    $cmdPy = Get-Command python.exe -CommandType Application -ErrorAction SilentlyContinue |
        Where-Object { $_.Source -notlike '*\Microsoft\WindowsApps\*' } |
        Select-Object -First 1
    if ($cmdPy) { $pythonExe = $cmdPy.Source }
}

# Inspect settings consent.
$settingsExists = Test-Path -LiteralPath $settingsPath -PathType Leaf
$allowApps = $false
$allowInput = $false
$settingsData = $null
if ($settingsExists) {
    try {
        $settingsData = Get-Content -LiteralPath $settingsPath -Raw -Encoding UTF8 | ConvertFrom-Json
        if ($settingsData.PSObject.Properties['allowDesktopApps'] -and $settingsData.allowDesktopApps -is [bool]) {
            $allowApps = [bool]$settingsData.allowDesktopApps
        }
        if ($settingsData.PSObject.Properties['allowSystemInput'] -and $settingsData.allowSystemInput -is [bool]) {
            $allowInput = [bool]$settingsData.allowSystemInput
        }
    } catch {
        $settingsData = $null
    }
}

# Inspect voice runtime and ASR assets.
$sherpaReady = Test-Path -LiteralPath (Join-Path $audioDir 'sherpa-onnx-c-api.dll') -PathType Leaf
$ortReady = Test-Path -LiteralPath (Join-Path $audioDir 'onnxruntime.dll') -PathType Leaf
$vadReady = Test-Path -LiteralPath (Join-Path $audioDir 'silero_vad.onnx') -PathType Leaf
$voiceRuntimeReady = $sherpaReady -and $ortReady -and $vadReady
$svModel = Join-Path $audioDir 'sense-voice\model.int8.onnx'
$svTokens = Join-Path $audioDir 'sense-voice\tokens.txt'
$sensevoiceReady = (Test-Path -LiteralPath $svModel -PathType Leaf) -and (Test-Path -LiteralPath $svTokens -PathType Leaf)

$qwen3Ready = $false
$ggDir = Join-Path $audioDir 'gg'
if ((Test-Path -LiteralPath (Join-Path $ggDir 'llama-server.exe') -PathType Leaf)) {
    $ggufs = @(Get-ChildItem -LiteralPath $ggDir -Filter '*.gguf' -File -ErrorAction SilentlyContinue | ForEach-Object { $_.Name.ToLowerInvariant() })
    $hasMmproj = @($ggufs | Where-Object { $_ -like '*mmproj*' }).Count -gt 0
    $hasAsr = @($ggufs | Where-Object { $_ -notlike '*mmproj*' -and ($_ -like '*asr*' -or $_ -like '*qwen3*') }).Count -gt 0
    $qwen3Ready = $hasMmproj -and $hasAsr
}
$asrReady = $sensevoiceReady -or $qwen3Ready

$modeArg = switch ($Mode) {
    'mic'    { '--mic' }
    'chat'   { '--chat' }
    'mcp'    { '--mcp' }
    'check'  { '--check' }
    'doctor' { 'doctor' }
}

$launchEnv = [ordered]@{
    KVMEM_URL                = $kvmemUrl
    DIVE_AUDIO_DIR           = $audioDir
    DIVE_PYTHON              = $pythonExe
    DIVE_CONFIRM_GATE        = if ($effectiveConfirmGate) { '1' } else { '0' }
    DIVE_APPEND_ONLY_HISTORY = if ($effectiveAppendOnly) { '1' } else { '0' }
    KVDIVE_SETTINGS          = $settingsPath
}

if ($DryRun) {
    $plan = [ordered]@{
        mode                = $Mode
        executable          = $kvdiveExe
        binary_exists       = (Test-Path -LiteralPath $kvdiveExe -PathType Leaf)
        args                = @($modeArg)
        environment         = $launchEnv
        voice_runtime_ready = $voiceRuntimeReady
        sensevoice_ready    = $sensevoiceReady
        qwen3_ready         = $qwen3Ready
        settings_path       = $settingsPath
        consent             = [ordered]@{
            allowDesktopApps  = $allowApps
            allowSystemInput  = $allowInput
            confirmGate       = $effectiveConfirmGate
            appendOnlyHistory = $effectiveAppendOnly
        }
    }
    $json = $plan | ConvertTo-Json -Depth 6
    if ([Console]::IsOutputRedirected -and [Console]::OutputEncoding.CodePage -ne 65001) {
        $json = [regex]::Replace($json, '[^\x00-\x7f]', { param($m) '\u{0:x4}' -f [int][char]$m.Value })
    }
    Write-Output $json
    exit 0
}

try {
    if (!(Test-Path -LiteralPath $kvdiveExe -PathType Leaf)) {
        throw (Msg `
            "未找到 Skydive 桌面代理程序：$kvdiveExe。请先解压完整安装包。" `
            "Skydive desktop agent binary not found: $kvdiveExe. Extract the complete KVMem package first.")
    }

    # For --check, doctor, or --mcp, apply env and invoke directly without interactive prompts.
    if ($Mode -eq 'check' -or $Mode -eq 'doctor' -or $Mode -eq 'mcp') {
        foreach ($key in $launchEnv.Keys) {
            [Environment]::SetEnvironmentVariable($key, $launchEnv[$key], 'Process')
        }
        & $kvdiveExe $modeArg
        exit $LASTEXITCODE
    }

    Write-Host (Msg '=== KVMem Skydive 模式 · 本地语音桌面助手 ===' '=== KVMem Skydive Mode · Local Voice Desktop Agent ===') -ForegroundColor Cyan
    Write-Host ("  KVMEM_URL        : $kvmemUrl")
    Write-Host ("  DIVE_AUDIO_DIR   : $audioDir")
    Write-Host ("  DIVE_CONFIRM_GATE: $($launchEnv.DIVE_CONFIRM_GATE)")
    Write-Host ("  DIVE_APPEND_ONLY : $($launchEnv.DIVE_APPEND_ONLY_HISTORY)")
    Write-Host ("  KVDIVE_SETTINGS  : $settingsPath")
    Write-Host (Msg '  热键：Alt+Space 指令栏 · Alt+Shift+S 紧急停止 · Alt+Shift+M 静音' `
                    '  Hotkeys: Alt+Space Spotlight · Alt+Shift+S Emergency Stop · Alt+Shift+M Mute')
    Write-Host ''

    # 1. Explicit desktop control consent check.
    if (-not ($allowApps -and $allowInput)) {
        Write-Host (Msg `
            "检测到安全授权尚未开启（allowDesktopApps=$allowApps, allowSystemInput=$allowInput）。" `
            "Desktop automation consent is not enabled yet (allowDesktopApps=$allowApps, allowSystemInput=$allowInput).") -ForegroundColor Yellow
        Write-Host (Msg `
            "Skydive 语音桌面控制需要在 $settingsPath 中明确开启 allowDesktopApps: true 与 allowSystemInput: true。" `
            "Skydive requires allowDesktopApps: true and allowSystemInput: true in $settingsPath.")
        if ($NonInteractive) {
            throw (Msg `
                '非交互模式下缺少安全授权，请在控制台「Skydive 模式」页签或 KV-Dive.settings.json 中开启授权。' `
                'Consent missing in non-interactive mode. Enable consent in the Console Skydive tab or KV-Dive.settings.json.')
        }
        $ans = Read-Host (Msg '是否现在写入授权并继续启动？(Y/N)' 'Enable both permissions and continue now? (Y/N)')
        if ($ans -notmatch '^(?i)y(?:es)?$') {
            Write-Host (Msg '已取消启动。你也可以在 KVMem 控制台的「Skydive 模式」页面进行授权配置。' `
                            'Launch cancelled. You can also configure consent in the KVMem Console Skydive tab.')
            exit 0
        }
        $targetWrite = $pkgSettings
        $obj = [ordered]@{}
        if ($settingsData -ne $null) {
            foreach ($prop in $settingsData.PSObject.Properties) {
                $obj[$prop.Name] = $prop.Value
            }
        }
        $obj['allowDesktopApps'] = $true
        $obj['allowSystemInput'] = $true
        $parentDir = Split-Path -Parent $targetWrite
        if ($parentDir -and !(Test-Path -LiteralPath $parentDir -PathType Container)) {
            New-Item -ItemType Directory -Force -Path $parentDir | Out-Null
        }
        $tmpFile = "$targetWrite.$PID.tmp"
        ($obj | ConvertTo-Json -Depth 10) | Set-Content -LiteralPath $tmpFile -Encoding UTF8
        Move-Item -LiteralPath $tmpFile -Destination $targetWrite -Force
        $settingsPath = $targetWrite
        $launchEnv.KVDIVE_SETTINGS = $settingsPath
        Write-Host (Msg "已写入授权至 $settingsPath。" "Saved consent to $settingsPath.") -ForegroundColor Green
    }

    # 2. Voice runtime & ASR model availability check before --mic.
    if ($Mode -eq 'mic' -and (-not $voiceRuntimeReady -or -not $asrReady)) {
        if (-not $voiceRuntimeReady -and $asrReady) {
            Write-Host (Msg `
                '未检测到完整的本地语音底座（sherpa-onnx-c-api.dll / onnxruntime.dll / silero_vad.onnx）。' `
                'Incomplete local voice runtime (sherpa-onnx-c-api.dll / onnxruntime.dll / silero_vad.onnx).') -ForegroundColor Yellow
        } elseif (-not $voiceRuntimeReady) {
            Write-Host (Msg `
                '未检测到本地语音底座或 SenseVoice-Small INT8 语音识别模型（自动测速择优镜像，CPU 运行 0 显存占用）。' `
                'Local voice runtime or SenseVoice-Small INT8 ASR model not found (auto-selects fastest verified mirror, CPU-only, 0 VRAM).') -ForegroundColor Yellow
        } else {
            Write-Host (Msg `
                '未检测到本地语音识别模型（SenseVoice-Small INT8，下载约 156 MB / 解压约 228 MB，CPU 运行，0 显存占用）。' `
                'Local ASR model not found (SenseVoice-Small INT8, ~156 MB download / ~228 MB unpacked, runs on CPU with 0 VRAM).') -ForegroundColor Yellow
        }
        if ($NonInteractive) {
            throw (Msg `
                '缺少语音底座或 SenseVoice 语音模型。请运行 scripts/install-skydive-voice.py，或使用 -Mode chat。' `
                'Voice runtime or SenseVoice ASR model missing. Run scripts/install-skydive-voice.py or use -Mode chat.')
        }
        $dl = Read-Host (Msg '是否现在自动修复/安装本地语音组件？(Y/N)' 'Automatically repair/install local voice assets now? (Y/N)')
        if ($dl -match '^(?i)y(?:es)?$') {
            if (!(Test-Path -LiteralPath $installerScript -PathType Leaf)) {
                throw (Msg "缺少安装脚本：$installerScript" "Missing installer script: $installerScript")
            }
            if (!(Test-Path -LiteralPath $pythonExe -PathType Leaf)) {
                throw (Msg '未找到可用的 Python 运行环境，无法执行自动下载。' 'No Python runtime found to execute voice installer.')
            }
            Write-Host (Msg '正在安装/修复本地语音组件（自动测速择优镜像），请稍候…' 'Installing/repairing local voice assets (auto-selecting fastest mirror), please wait...') -ForegroundColor Cyan
            & $pythonExe -X utf8 -I $installerScript --target-dir $audioDir --component all
            if ($LASTEXITCODE -ne 0) {
                throw (Msg '本地语音组件安装失败，请检查网络连接后重试，或先使用 -Mode chat。' `
                           'Local voice asset installation failed. Check network and retry, or use -Mode chat.')
            }
            Write-Host (Msg '本地语音组件安装完成！' 'Local voice assets installed successfully!') -ForegroundColor Green
        } else {
            Write-Host (Msg '已取消语音启动。可使用 -Mode chat 启动文字浮窗模式，或在控制台「Skydive 模式」一键安装。' `
                            'Cancelled voice launch. Use -Mode chat for Text HUD mode, or install from the Console Skydive tab.')
            exit 0
        }
    }

    # 3. Best-effort probe of local KVMem endpoint.
    $kvmemUp = $false
    try {
        $resp = Invoke-WebRequest -Uri "$kvmemUrl/health" -TimeoutSec 2 -UseBasicParsing -ErrorAction Stop
        if ($resp.StatusCode -eq 200) { $kvmemUp = $true }
    } catch {
        $kvmemUp = $false
    }
    if (-not $kvmemUp) {
        Write-Host (Msg `
            "提示：未检测到 $kvmemUrl 上运行中的 KVMem 推理服务。请先通过 START-HERE-CN.bat 启动模型服务（推荐 PolyStrata · Skydive 语音桌面模板）。" `
            "Warning: No KVMem inference server responded at $kvmemUrl. Start one via START-HERE-EN.bat first (PolyStrata · Skydive Voice Desktop preset recommended).") -ForegroundColor Yellow
        if (-not $NonInteractive) {
            $cont = Read-Host (Msg '仍要继续启动 Skydive 模式吗？(Y/N)' 'Launch Skydive Mode anyway? (Y/N)')
            if ($cont -notmatch '^(?i)y(?:es)?$') { exit 0 }
        }
    }

    foreach ($key in $launchEnv.Keys) {
        [Environment]::SetEnvironmentVariable($key, $launchEnv[$key], 'Process')
    }

    Push-Location -LiteralPath $kvdiveDir
    try {
        & $kvdiveExe $modeArg
        exit $LASTEXITCODE
    } finally {
        Pop-Location
    }
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
    exit 1
}

# Data-only adapter from the shared launcher to PolyStrata's Python frontend.
param([Parameter(Mandatory)][System.Collections.IDictionary]$Parameters,
      [Parameter(Mandatory)][string]$Root,[string[]]$WorkerArgs=@(), [hashtable]$TokenPlan)
$ErrorActionPreference='Stop'
$recallBound=@{};foreach($key in $Parameters.Keys){$recallBound[$key]=$Parameters[$key]}
$layerwise=$Parameters.ContainsKey('RecallStrategy') -and $Parameters.RecallStrategy -eq 'layerwise'
if ($TokenPlan) {
    $copy=@{}; foreach ($key in $Parameters.Keys) { $copy[$key]=$Parameters[$key] }
    foreach ($key in $TokenPlan.effective.Keys) { $copy[$key]=$TokenPlan.effective[$key] }
    $Parameters=$copy
}
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'query-scoring.ps1')
if($Parameters.ContainsKey('ReplayMaxTokens')) {
    if($Parameters.ContainsKey('QueryReplayMaxTokens') -and $Parameters.QueryReplayMaxTokens -ne $Parameters.ReplayMaxTokens) { throw 'ReplayMaxTokens conflicts with QueryReplayMaxTokens' }
    $Parameters['QueryReplayMaxTokens']=$Parameters.ReplayMaxTokens
}
function Setting($name,$default) { if($Parameters.ContainsKey($name)) { $Parameters[$name] } else { $default } }
foreach($name in @('StageLayers','TensorParallel','TensorSplit','FastPrefill','NgramDrafts','NgramMinMatch','DeviceProfile','KvTypeK','KvTypeV','AdaptiveMtp','LogLevel')) {
    if($Parameters.ContainsKey($name)) { throw "PolyStrata does not expose -$name in this integration" }
}
if((Setting 'ReasoningEffort' '') -notin @('','none','minimal','low','medium','high','xhigh','max')) { throw 'PolyStrata reasoning effort must be none, minimal, low, medium, high, xhigh or max' }
if(((Setting 'ThinkingMode' 'default') -eq 'off' -and (Setting 'ReasoningEffort' '') -notin @('','none')) -or ((Setting 'ThinkingMode' 'default') -eq 'on' -and (Setting 'ReasoningEffort' '') -eq 'none')) { throw 'ThinkingMode conflicts with ReasoningEffort' }
$dmtpDir=Setting 'DmtpDir' ''
$dmtpWeights=Setting 'DmtpWeights' 'auto'
$draftScreen=[bool](Setting 'DraftScreen' $false)
$leviathan=[bool](Setting 'Leviathan' $false)
$mode=Setting 'SpeculativeMode' $(if($dmtpDir){'dmtp'}elseif((Setting 'MtpDrafts' 0) -gt 0){'mtp'}else{'none'})
$count=Setting 'DraftTokens' (Setting 'MtpDrafts' $(if($mode -eq 'dmtp'){7}elseif($mode -eq 'dflash2'){5}elseif($mode -eq 'mtp'){3}elseif($mode -eq 'guess'){2}else{0}))
if($Parameters.ContainsKey('MtpDrafts') -and $Parameters.ContainsKey('DraftTokens') -and $Parameters.MtpDrafts -ne $count) { throw 'DraftTokens conflicts with MtpDrafts' }
$maxDrafts=if($mode -in @('dmtp','dflash2')){7}else{3}
if($mode -notin @('none','mtp','dmtp','dflash2','guess') -or ($mode -eq 'none' -and ($count -or $dmtpDir)) -or ($mode -in @('mtp','dmtp','dflash2','guess') -and ($count -lt 1 -or $count -gt $maxDrafts)) -or (Setting 'DraftPolicy' 'adaptive') -notin @('fixed','adaptive')) { throw "PolyStrata $mode supports a draft ceiling from 1 to $maxDrafts" }
if($mode -eq 'dmtp' -and (Setting 'Concurrency' 1) -gt 1) { throw 'PolyStrata DMTP requires Concurrency=1 (solo mode)' }
if($dmtpWeights -notin @('auto','nvfp4','q8','bf16')) { throw 'DmtpWeights must be auto, nvfp4, q8 or bf16' }
$worker=Setting 'Worker' (Join-Path $Root 'workers/polystrata/strata-poly.exe')
if(!$worker) { $worker=Join-Path $Root 'workers/polystrata/strata-poly.exe' }
$model=Setting 'Model' ''
$tree=Setting 'PolystrataSource' (Join-Path $Root 'backends/polystrata')
if(!$tree) { $tree=Join-Path $Root 'backends/polystrata' }
$tokenizer=Setting 'Tokenizer' ''
$frontend=Join-Path $tree 'terminal/serve/server.py'
if(!(Test-Path -LiteralPath $frontend -PathType Leaf)) { $frontend=Join-Path $tree 'serve/server.py' }
foreach($entry in @(@('Worker',$worker),@('Model',$model),@('frontend',$frontend))) {
    if(!$entry[1] -or !(Test-Path -LiteralPath $entry[1] -PathType Leaf)) { throw "Missing PolyStrata $($entry[0]): $($entry[1])" }
}
$python=Setting 'Python' (Join-Path $Root 'runtime/python/python.exe')
if(!$python) { $python=Join-Path $Root 'runtime/python/python.exe' }
if(!(Test-Path -LiteralPath $python -PathType Leaf)) {
    if(Setting 'Python' '') {throw "Missing Python executable: $python"}
    $python=(Get-Command python -ErrorAction Stop).Source
}
$worker=(Resolve-Path -LiteralPath $worker).Path;$model=(Resolve-Path -LiteralPath $model).Path;$python=(Resolve-Path -LiteralPath $python).Path
$workerDir=Split-Path $worker
$workerRocmDir=Join-Path $workerDir 'rocm'
$workerParent=Split-Path $workerDir
$workerPkgRoot=if((Split-Path -Leaf $workerDir) -ieq 'polystrata' -and (Split-Path -Leaf $workerParent) -ieq 'workers'){Split-Path $workerParent}else{''}
$rootPrefix=$Root.TrimEnd('\','/')+[IO.Path]::DirectorySeparatorChar
$workerUnderRoot=$workerDir.Equals($Root.TrimEnd('\','/'), [StringComparison]::OrdinalIgnoreCase) -or
    ($workerDir.TrimEnd('\','/')+[IO.Path]::DirectorySeparatorChar).StartsWith($rootPrefix, [StringComparison]::OrdinalIgnoreCase)
$sharedRocmCandidates=@()
$cudaDirs=@($workerDir)
if($workerPkgRoot) {
    $sharedRocmCandidates += (Join-Path $workerPkgRoot 'runtime/rocm')
    $cudaDirs += (Join-Path $workerPkgRoot 'runtime/cuda')
}
if($workerUnderRoot) {
    $sharedRocmCandidates += (Join-Path $Root 'runtime/rocm')
    $cudaDirs += (Join-Path $Root 'runtime/cuda')
}
$sharedRocmDir=$sharedRocmCandidates | Where-Object { Test-Path -LiteralPath (Join-Path $_ 'bin/amdhip64_7.dll') -PathType Leaf } | Select-Object -First 1
$peBackend=Get-KVMemPeGpuBackend $worker
$workerHasCuda=($peBackend -eq 'cuda') -or (@($cudaDirs | Where-Object { Test-Path -LiteralPath $_ -PathType Container } | ForEach-Object {
    Get-ChildItem -LiteralPath $_ -Filter 'cublas64_*.dll' -File -ErrorAction SilentlyContinue
}).Count -gt 0)
$workerIsHip=($peBackend -eq 'hip') -or (Test-Path -LiteralPath (Join-Path $workerRocmDir 'bin/amdhip64_7.dll') -PathType Leaf) -or (Test-Path -LiteralPath (Join-Path $workerDir 'amdhip64_7.dll') -PathType Leaf) -or ([bool]$sharedRocmDir -and !$workerHasCuda)
$workerIsCuda=$workerHasCuda -and !$workerIsHip
$rocmPath=Setting 'RocmPath' ''
$gpu=Setting 'Gpu' $(if($workerIsHip -or $rocmPath){''}else{$env:CUDA_VISIBLE_DEVICES})
$gpuIsHipUuid=$gpu -match '^GPU-[0-9a-fA-F]{32}$'
$gpuIsOrdinal=$gpu -match '^[0-9]{1,10}$'
if($workerIsHip -and !$gpuIsHipUuid -and !$gpuIsOrdinal) { throw '[KVMEM_CONFIG] This PolyStrata worker is an AMD HIP build; select an AMD GPU.' }
if($workerIsCuda -and ($gpuIsHipUuid -or $gpuIsOrdinal -or [bool]$rocmPath)) { throw '[KVMEM_CONFIG] This PolyStrata worker is an NVIDIA CUDA build; select an NVIDIA GPU.' }
$useHip=$workerIsHip -or [bool]$rocmPath -or $gpuIsHipUuid -or $gpuIsOrdinal
$polyBackend=if($useHip){'hip'}else{'cuda'}
$rocmRoot=''
$hipOrdinal=$gpu
$monitorDevices=@()
if($useHip) {
    if($rocmPath) {
        if(!(Test-Path -LiteralPath (Join-Path $rocmPath 'bin/amdhip64_7.dll') -PathType Leaf)) { throw "[KVMEM_CONFIG] Missing ROCm runtime: $(Join-Path $rocmPath 'bin/amdhip64_7.dll')" }
        $rocmRoot=(Resolve-Path -LiteralPath $rocmPath).Path
    } elseif(Test-Path -LiteralPath (Join-Path $workerRocmDir 'bin/amdhip64_7.dll') -PathType Leaf) {
        $rocmRoot=(Resolve-Path -LiteralPath $workerRocmDir).Path
    } elseif($sharedRocmDir) {
        $rocmRoot=(Resolve-Path -LiteralPath $sharedRocmDir).Path
    } elseif($env:ROCM_PATH -and (Test-Path -LiteralPath (Join-Path $env:ROCM_PATH 'bin/amdhip64_7.dll') -PathType Leaf)) {
        $rocmRoot=(Resolve-Path -LiteralPath $env:ROCM_PATH).Path
    } elseif($env:HIP_PATH -and (Test-Path -LiteralPath (Join-Path $env:HIP_PATH 'bin/amdhip64_7.dll') -PathType Leaf)) {
        $rocmRoot=(Resolve-Path -LiteralPath $env:HIP_PATH).Path
    }
    if($gpuIsHipUuid) {
        $hipDll=if($rocmRoot){Join-Path $rocmRoot 'bin/amdhip64_7.dll'}elseif(Test-Path -LiteralPath (Join-Path $workerDir 'amdhip64_7.dll') -PathType Leaf){Join-Path $workerDir 'amdhip64_7.dll'}else{''}
        if(!$hipDll) { throw '[KVMEM_CONFIG] Windows HIP runtime (amdhip64_7.dll) not found; configure RocmPath or use an AMD PolyStrata package.' }
        $hwInfo=New-KVMemProcessInfo $python @('-I',(Join-Path $Root 'scripts/console_hardware.py'),'--hip-devices',$hipDll)
        foreach($k in 'HIP_VISIBLE_DEVICES','ROCR_VISIBLE_DEVICES','CUDA_VISIBLE_DEVICES') { $null=$hwInfo.EnvironmentVariables.Remove($k) }
        $hwInfo.RedirectStandardOutput=$true;$hwInfo.RedirectStandardError=$true
        $hwProc=[Diagnostics.Process]::Start($hwInfo)
        $hwOut=$hwProc.StandardOutput.ReadToEndAsync();$hwErr=$hwProc.StandardError.ReadToEndAsync()
        try {
            if(!$hwProc.WaitForExit(10000)) { $hwProc.Kill(); throw '[KVMEM_CONFIG] Windows HIP device enumeration timed out' }
            $devices=if($hwProc.ExitCode -eq 0 -and $hwOut.Result.Trim()){@($hwOut.Result | ConvertFrom-Json)}else{@()}
        } finally { $hwProc.Dispose() }
        $matches=@($devices | Where-Object { $_.uuid -and $_.uuid.ToLowerInvariant() -eq $gpu.ToLowerInvariant() })
        if($matches.Count -ne 1) { throw "[KVMEM_CONFIG] Windows HIP device $gpu is missing or ambiguous; refresh GPU selection" }
        $matched=$matches[0]
        $hipOrdinal=[string]$matched.ordinal
        $devRecord=@{rank=0;hip_ordinal=[int]$matched.ordinal;uuid=[string]$matched.uuid;name=[string]$matched.name}
        if($matched.PSObject.Properties['pci_bus_id'] -and $matched.pci_bus_id) { $devRecord.pci_bus_id=[string]$matched.pci_bus_id }
        $monitorDevices=@($devRecord)
    } elseif(!$gpuIsOrdinal) {
        throw '[KVMEM_CONFIG] PolyStrata HIP requires an AMD GPU UUID or non-negative device ordinal'
    }
    $arguments=@((Join-Path $Root 'tools/polystrata/server.py'),'--source',$tree,'--worker',$worker,'--model',$model,'--backend','hip','--gpu',$hipOrdinal)
} else {
    if($gpu -notmatch '^GPU-[0-9a-fA-F-]{8,64}$') { throw 'PolyStrata requires one GPU UUID' }
    $arguments=@((Join-Path $Root 'tools/polystrata/server.py'),'--source',$tree,'--worker',$worker,'--model',$model,'--gpu',$gpu)
}
$arguments+=@('--kvmem-block-tokens',[string](Setting 'BlockTokens' 32))
if ((Setting 'CacheMinTokens' 0) -gt 0) { $arguments+=@('--cache-min-tokens',[string]$Parameters.CacheMinTokens) }
$arguments+=@('--thinking-mode',[string](Setting 'ThinkingMode' 'default'))
if($Parameters.ContainsKey('ThinkingBudget')) { $arguments+=@('--thinking-budget',[string]$Parameters.ThinkingBudget) }
if(Setting 'ReasoningEffort' '') { $arguments+=@('--reasoning-effort',[string]$Parameters.ReasoningEffort) }
if($Parameters.ContainsKey('PreserveThinking')) {
    $arguments += $(if ($Parameters.PreserveThinking) { '--preserve-thinking' } else { '--no-preserve-thinking' })
}
if($tokenizer) {
    if(!(Test-Path -LiteralPath (Join-Path $tokenizer 'tokenizer.json') -PathType Leaf)) {throw "Missing PolyStrata tokenizer: $tokenizer"}
    $arguments+=@('--tokenizer',(Resolve-Path -LiteralPath $tokenizer).Path)
}
$map=@{Host='ListenHost';Port='Port';Context='Context';Budget='Budget';Reserve='Reserve';'host-mib'='HostMiB';Prefill='Prefill';'max-tokens'='MaxTokens';'vram-reserve-mib'='VramReserveMiB';Sink='SinkTokens';Recent='RecentTokens';'retained-sessions'='RetainedSessions';Concurrency='Concurrency';'model-alias'='ModelAlias';'chat-template-file'='ChatTemplateFile';'disk-path'='DiskPath';'disk-mib'='DiskMiB'}
$defaults=@{ListenHost='127.0.0.1';Port=18200;Context=262144;Budget=16384;Reserve=2048;HostMiB=16384;Prefill=1024;MaxTokens=1024;VramReserveMiB=256;RetainedSessions=[Math]::Max(4,1+[int](Setting 'Concurrency' 1));Concurrency=1;QueryMaxTokens=512;ReplayMaxTokens=2048}
foreach($key in $map.Keys) {
    $name=$map[$key]
    if($name -in @('SinkTokens','RecentTokens') -and (($TokenPlan -and $TokenPlan.sources[$name] -eq 'auto') -or (!$TokenPlan -and (!$recallBound.ContainsKey($name) -or [long]$recallBound[$name] -eq 0L)))) {continue}
    if($Parameters.ContainsKey($name)) { $arguments+=@(('--'+$key.ToLowerInvariant()),[string]$Parameters[$name]) }
    elseif($defaults.ContainsKey($name)) { $arguments+=@(('--'+$key.ToLowerInvariant()),[string]$defaults[$name]) }
}
$kv=Setting 'KvType' $(if($mode -eq 'dflash2'){'q8_0'}else{'f16'})
if($kv -notin @('f16','q8_0','int8','int8k','fp8','nvfp4','q4_0','sk4v4','sk4v2')) { throw 'PolyStrata KV formats: Qwen4 f16/q8_0/nvfp4/sk4v4/sk4v2 (CUDA SM80+), Qwen3.5 f16/q8_0, Gemma f16/int8/int8k, Inkling f16/fp8/q8_0/q4_0 (Q4_0 requires Windows CUDA SM80+ and concurrency 1)' }
if($kv -eq 'q4_0' -and ($useHip -or (Setting 'Concurrency' 1) -ne 1)) { throw 'Inkling Q4_0 KV requires Windows CUDA SM80+ and concurrency 1' }
if($kv -in @('sk4v4','sk4v2') -and ($useHip -or !$layerwise -or (Setting 'BlockTokens' 32) -ne 64 -or $count -or (Setting 'Vision' $false) -or (Setting 'Concurrency' 1) -ne 1)) {
    throw 'SealKV requires CUDA SM80+, Layerwise with 64-token blocks, one text stream and no drafts'
}
if($kv -eq 'nvfp4' -and $useHip) { throw 'PolyStrata NVFP4 KV requires Qwen4 on CUDA SM80+' }
$arguments+=@('--kv-type',$kv,'--mtp-drafts',[string]$count)
if($layerwise -or $mode -in @('dmtp','dflash2')){$arguments+=@('--draft-method',$mode)}
$draft=Setting 'DraftModel' ''
if($mode -eq 'dflash2') {
    if($useHip -or $layerwise -or $kv -ne 'q8_0' -or $dmtpDir -or (Setting 'Vision' $false) -or (Setting 'Concurrency' 1) -gt 8) {
        throw 'PolyStrata DFlash2 requires one CUDA GPU, 1..8 slots, legacy Q8_0 KV, text-only and no DMTP'
    }
    if(!$draft -or !(Test-Path -LiteralPath $draft -PathType Leaf) -or [IO.Path]::GetExtension($draft) -ne '.safetensors') {
        throw 'PolyStrata DFlash2 requires a .safetensors DraftModel with adjacent config.json'
    }
    $arguments+=@('--draft-model',(Resolve-Path -LiteralPath $draft).Path)
} elseif($draft) {
    if(!$count -or !(Test-Path -LiteralPath $draft -PathType Leaf) -or [IO.Path]::GetExtension($draft) -ne '.gguf') {throw 'DraftModel requires enabled MTP/DMTP and an existing matching GGUF'}
    $arguments+=@('--draft-model',(Resolve-Path -LiteralPath $draft).Path)
}
if($dmtpDir) {
    if($dmtpDir.ToLowerInvariant() -eq 'auto') {
        $arguments+=@('--dmtp-dir','auto')
    } else {
        if(!(Test-Path -LiteralPath $dmtpDir -PathType Container)) { throw "Missing PolyStrata DMTP directory: $dmtpDir" }
        $arguments+=@('--dmtp-dir',(Resolve-Path -LiteralPath $dmtpDir).Path)
    }
}
if(($dmtpDir -or $mode -eq 'dmtp') -and $dmtpWeights -ne 'auto') { $arguments+=@('--dmtp-weights',$dmtpWeights) }
if($Parameters.ContainsKey('BatchMtpCap')) {
    if ($useHip) { throw 'BatchMtpCap requires Qwen4 on CUDA' }
    $arguments+=@('--batch-mtp','--batch-mtp-cap',[string]$Parameters.BatchMtpCap)
}
if(Setting 'DraftVocabFile' '') {
    $vocab=Setting 'DraftVocabFile' ''
    if ($vocab -cne 'en-cjk') { $vocab=(Resolve-Path -LiteralPath $vocab -ErrorAction Stop).Path }
    $arguments+=@('--draft-vocab-file',$vocab)
}
if($draftScreen) { $arguments+='--draft-screen' }
if($leviathan) { $arguments+='--leviathan' }
# Reuse the shared default/validation contract, translating only flag names.
if ($Parameters.ContainsKey('QueryPeakPercent')) {
    $arguments+=@('--query-peak-percent',[string]$Parameters.QueryPeakPercent)
}
$scoring=@(Get-KVMemQueryScoringArgs $Parameters)
foreach($value in $scoring) {
    if($value -eq '--no-kvmem-lrfu') { $arguments+='--no-lrfu' }
    elseif($value -eq '--no-kvmem-layerwise-sample-thinking') { $arguments+='--no-layerwise-sample-thinking' }
    elseif($value -eq '--kvmem-query-replay-max-tokens') { $arguments+='--replay-max-tokens' }
    elseif($value -like '--kvmem-*') { $arguments+=($value -replace '^--kvmem-','--') }
    else { $arguments+=$value }
}
# Pin windows are consumed by serve.kvmem, never by the native worker.
$pinOptions=[ordered]@{PinEditSteps='--pin-edit-steps';PinRereadSteps='--pin-reread-steps';
                        PinReadSteps='--pin-read-steps';PinCap='--pin-cap';PinRatio='--pin-ratio'}
foreach($key in $pinOptions.Keys) {
    if(!$Parameters.ContainsKey($key)) { continue }
    $value=$Parameters[$key]
    if($key -eq 'PinRatio') {
        if([decimal]::Round($value,6) -ne $value) { throw 'PinRatio accepts at most six decimal places' }
        $value=$value.ToString('0.######',[Globalization.CultureInfo]::InvariantCulture)
    }
    $arguments+=@($pinOptions[$key],[string]$value)
}
$visionResidency=Setting 'VisionResidency' 'resident'
if($visionResidency -notin @('resident','overlay','cpu')) { throw "Unsupported PolyStrata VisionResidency: $visionResidency" }
if($visionResidency -eq 'overlay') {
    if(!(Setting 'Vision' $false)) { throw 'GPU Vision overlay requires -Vision and a single NVIDIA GPU' }
    if($useHip) { throw '[KVMEM_CONFIG] PolyStrata GPU Vision overlay is not supported on AMD HIP' }
}
if(Setting 'Vision' $false) {
    $visionDevice=if($visionResidency -eq 'cpu'){'cpu'}else{'gpu'}
    $visionWorker=Setting 'VisionWorker' ''
    $mmproj=Setting 'Mmproj' ''
    if(!$visionWorker) {
        $cpuVision=Join-Path $workerDir 'strata-vision.exe'
        $hipVision=Join-Path $workerDir 'strata-vision-hip.exe'
        if($useHip) {
            if($visionDevice -eq 'cpu') {
                $visionWorker=if(Test-Path -LiteralPath $cpuVision -PathType Leaf){$cpuVision}elseif(Test-Path -LiteralPath $hipVision -PathType Leaf){$hipVision}else{$cpuVision}
            } else {
                $visionWorker=if(Test-Path -LiteralPath $hipVision -PathType Leaf){$hipVision}else{$cpuVision}
            }
        } else {
            $visionWorker=$cpuVision
        }
    }
    if(!$mmproj) {
        $folder=Split-Path $model
        $stem=[IO.Path]::GetFileNameWithoutExtension($model)
        $exact=@(@((Join-Path $folder "$stem-mmproj.gguf"),(Join-Path $folder "mmproj-$stem.gguf")) | Where-Object { Test-Path -LiteralPath $_ -PathType Leaf })
        $candidates=@(if($exact.Count) { $exact } else { Get-ChildItem -LiteralPath $folder -File -Force | Where-Object { $_.Name -match 'mmproj' -and $_.Extension -eq '.gguf' -and $_.FullName -ne $model } | ForEach-Object { $_.FullName } })
        if($candidates.Count -ne 1) { throw 'Vision requires -Mmproj: no unique adjacent projector was found; select the matching GGUF in Templates & vision > Vision assets' }
        $mmproj=$candidates[0]
    }
    if([IO.Path]::GetExtension($mmproj) -ne '.gguf') { throw 'Mmproj must be an existing matching GGUF file' }
    foreach($asset in @($visionWorker,$mmproj)) { if(!(Test-Path -LiteralPath $asset -PathType Leaf)) { throw "Missing PolyStrata vision asset: $asset" } }
    $visionWorker=(Resolve-Path -LiteralPath $visionWorker).Path
    $mmproj=(Resolve-Path -LiteralPath $mmproj).Path
    $arguments+=@('--vision-worker',$visionWorker,'--mmproj',$mmproj,'--vision-tokens',[string](Setting 'VisionTokens' 1024),'--vision-device',$visionDevice)
    if($visionResidency -eq 'overlay') { $arguments+='--vision-elastic' }
}
if($WorkerArgs.Count) { $arguments+=@('--')+$WorkerArgs }
$effective=@{};foreach($key in $Parameters.Keys){if($key -ne 'ApiKey'){$val=$Parameters[$key];$effective[$key]=if($val -is [System.Management.Automation.SwitchParameter]){[bool]$val.IsPresent}else{$val}}}
$effective.Backend='polystrata';$effective.Model=$model;$effective.Worker=$worker;$effective.Gpu=$gpu
$effective.SpeculativeMode=$mode;$effective.DraftTokens=$count;$effective.DraftPolicy=if($count -and ($mode -eq 'dflash2' -or !($draft -and (Setting 'Concurrency' 1) -gt 1))){'adaptive'}else{'fixed'}
$effective.KvType=$kv;$effective.Concurrency=[int](Setting 'Concurrency' 1);$effective.BlockTokens=[int](Setting 'BlockTokens' 32)
$effective.Reserve=[int](Setting 'Reserve' 2048);$effective.Vision=[bool](Setting 'Vision' $false);$effective.VisionResidency=$visionResidency
$effective.CacheMinTokens=[int](Setting 'CacheMinTokens' 0)
$environment=if($useHip){@{}}else{@{CUDA_DEVICE_ORDER='PCI_BUS_ID'}}
if($useHip -and $rocmRoot) {
    $environment.ROCM_PATH=$rocmRoot
    $environment.HIP_PATH=$rocmRoot
    $environment.PATH=(Join-Path $rocmRoot 'bin')+[IO.Path]::PathSeparator+$env:PATH
}
if(Setting 'ApiKey' '') { $environment.STRATA_API_KEY=$Parameters.ApiKey }
if(Setting 'DryRun' $false) {
    $safeEnv=@{};foreach($key in $environment.Keys) { $safeEnv[$key]=if($key -eq 'STRATA_API_KEY'){'<redacted>'}else{$environment[$key]} }
    $checkInfo=New-KVMemProcessInfo $python (@($arguments[0],'--dry-run')+@($arguments | Select-Object -Skip 1))
    foreach($key in $environment.Keys) { $checkInfo.EnvironmentVariables[$key]=$environment[$key] }
    $checkInfo.RedirectStandardOutput=$true;$checkInfo.RedirectStandardError=$true
    $check=[Diagnostics.Process]::Start($checkInfo)
    $outputTask=$check.StandardOutput.ReadToEndAsync();$errorTask=$check.StandardError.ReadToEndAsync()
    try {
        if(!$check.WaitForExit(30000)) { $check.Kill();throw 'PolyStrata configuration check timed out' }
        $checkedOutput=$outputTask.Result;$checkedError=$errorTask.Result
        if($check.ExitCode) {
            $reason=($checkedError -split "`n" | Where-Object { $_ -match 'error:' } | Select-Object -Last 1) -replace '^.*?error:\s*',''
            if(!$reason) { $reason=$checkedError.Trim() }
            throw "[KVMEM_CONFIG] $reason"
        }
        $resolved=$checkedOutput | ConvertFrom-Json
        $effective.PreserveThinking=$resolved.preserve_thinking
        $safeEnv.STRATA_FATTN=$resolved.env.STRATA_FATTN
        $safeEnv.STRATA_FDEC=$resolved.env.STRATA_FDEC
        foreach($key in @('STRATA_POLY_AUTO_PLE_DIRECT','KVMEM_ASYNC_CAPTURE','KVMEM_POLY_DIRECT_SLOTS','KVMEM_POLY_COMPACT_STEP',
                          'KVMEM_POLY_RETAIN_VIEW','KVMEM_POLY_QWEN4_FAST_BATCH')) {
            $setting=$resolved.env.PSObject.Properties[$key]
            if($null -ne $setting) { $safeEnv[$key]=$setting.Value }
        }
    } finally { $check.Dispose() }
    $plan=@{token_settings=$TokenPlan;effective_parameters=$effective;effective_settings=@{block_tokens=[int](Setting 'BlockTokens' 32);draft_policy=$effective.DraftPolicy;draft_tokens=$count;model_alias=$resolved.model_name;max_tokens=$resolved.kvmem_default_max_tokens;preserve_thinking=$resolved.preserve_thinking;vram_reserve_mib=$resolved.kvmem_vram_reserve_mib};backend='polystrata';gpu_backend=$polyBackend;native_argv=@($resolved.exe)+@($resolved.args);argv=@($python)+$arguments;environment=$safeEnv;capabilities=@{architectures=@('qwen35moe','gemma4','inkling2_loop','qwen4exp');gpu_count=1;batch_mtp=[bool]$resolved.kvmem_batch_mtp;solo_mtp=($count -gt 0 -and $mode -ne 'dflash2');dflash2=($mode -eq 'dflash2');batch_dflash2=[bool]$resolved.kvmem_batch_dflash2;concurrency=(Setting 'Concurrency' 1);kv_type=$kv;storage_quota='process'}}
    if($resolved.PSObject.Properties['kvmem_working_set']) { $plan.kvmem_working_set=$resolved.kvmem_working_set }
    if($monitorDevices.Count) { $plan.monitor_devices=$monitorDevices }
    $json = $plan | ConvertTo-Json -Depth 8
    # Windows PowerShell may encode redirected output in the system code page.
    # Keep file paths round-trippable in the launcher's UTF-8 JSON protocol.
    if ([Console]::IsOutputRedirected -and [Console]::OutputEncoding.CodePage -ne 65001) {
        $json = [regex]::Replace($json, '[^\x00-\x7f]', { param($m) '\u{0:x4}' -f [int][char]$m.Value })
    }
    $json
    return
}
Invoke-KVMemRecallWorkerCheck $worker $effective $Root
$info=New-KVMemProcessInfo $python $arguments
foreach($key in $environment.Keys) { $info.EnvironmentVariables[$key]=$environment[$key] }
$child=[Diagnostics.Process]::Start($info)
try { while(!$child.WaitForExit(250)) {} ; if($child.ExitCode) { throw "PolyStrata exited with code $($child.ExitCode)" } }
finally { if(!$child.HasExited) { $child.Kill();$child.WaitForExit() };$child.Dispose() }


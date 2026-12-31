#Requires -Version 5.1
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Worker,[string]$VisionWorker,[string]$VisionHipWorker,
      [Parameter(Mandatory)][string]$OutputDir,[string]$PythonRuntime,
      [ValidateSet('cuda','hip')][string]$Backend='cuda',
      [string]$CudaPath=$env:CUDA_PATH,[string]$CudaArchs,
      [string]$RocmRoot,[string]$HipArchs,[string]$RocmVersion,[string]$Target,
      [string]$ValidationReport,[string]$GgmlSource,
      [string]$PolystrataSource,
      [string]$ChatUiDir,
      [string]$Version,
      [switch]$ComponentOnly)
$ErrorActionPreference='Stop'
Set-StrictMode -Version Latest
. (Join-Path $PSScriptRoot 'native-process.ps1')
function Get-LongPath([string]$Path) {
    $full=[IO.Path]::GetFullPath($Path)
    if($full.StartsWith('\\?\')) { return $full }
    if($full.StartsWith('\\')) { return '\\?\UNC\'+$full.Substring(2) }
    return '\\?\'+$full
}
function Copy-LongFile([string]$Source,[string]$Destination) {
    $src=Get-LongPath $Source;$dst=Get-LongPath $Destination
    $parent=[IO.Path]::GetDirectoryName($dst)
    if($parent) { [IO.Directory]::CreateDirectory($parent) | Out-Null }
    [IO.File]::Copy($src,$dst,$true)
}
function Copy-LongTree([string]$SourceDir,[string]$DestinationDir) {
    $srcRoot=(Get-LongPath $SourceDir).TrimEnd('\');$dstRoot=(Get-LongPath $DestinationDir).TrimEnd('\')
    [IO.Directory]::CreateDirectory($dstRoot) | Out-Null
    foreach($file in [IO.Directory]::EnumerateFiles($srcRoot,'*',[IO.SearchOption]::AllDirectories)) {
        $target=$dstRoot+'\'+$file.Substring($srcRoot.Length+1)
        $parent=[IO.Path]::GetDirectoryName($target)
        if($parent) { [IO.Directory]::CreateDirectory($parent) | Out-Null }
        [IO.File]::Copy($file,$target,$true)
    }
}
function Get-LongFileSha256([string]$Path) {
    $sha=[Security.Cryptography.SHA256]::Create()
    $fs=[IO.File]::OpenRead((Get-LongPath $Path))
    try { return ([BitConverter]::ToString($sha.ComputeHash($fs))).Replace('-','').ToLowerInvariant() }
    finally { $fs.Dispose();$sha.Dispose() }
}
$root=[IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../..'))
$poly=if($PolystrataSource){[IO.Path]::GetFullPath($PolystrataSource)}else{Join-Path $root 'backends/polystrata'}
$terminal=Join-Path $poly 'terminal'
if (!(Test-Path -LiteralPath (Join-Path $terminal 'serve/server.py'))) {$terminal=$poly}
$out=[IO.Path]::GetFullPath($OutputDir)
if((Test-Path -LiteralPath $out) -and !$ComponentOnly) { throw 'OutputDir must be new' }
if (!$ComponentOnly) {
    if (!$ChatUiDir) { $ChatUiDir = Join-Path $root 'build/share/kvmem/ui' }
    $chatManifest = Join-Path $ChatUiDir 'ui-build.json'
    if (!(Test-Path -LiteralPath $chatManifest) -or (Get-Content -LiteralPath $chatManifest -Raw | ConvertFrom-Json).console_chat_protocol -ne 1) { throw 'Supply -ChatUiDir with the unified console chat build' }
}
if($ComponentOnly) {
    foreach($reserved in @('workers/polystrata','backends/polystrata','runtime/python')) {
        if(Test-Path -LiteralPath (Join-Path $out $reserved)) {throw "PolyStrata component destination exists: $reserved"}
    }
}
if(!(Get-Command dumpbin -ErrorAction SilentlyContinue)) { throw 'Run from the x64 Visual Studio developer shell' }
if($VisionHipWorker -and $Backend -ne 'hip') { throw 'VisionHipWorker requires -Backend hip' }
foreach($path in @($Worker)+@($VisionWorker,$VisionHipWorker | Where-Object {$_})) { if(!(Test-Path -LiteralPath $path -PathType Leaf)) { throw "Missing worker: $path" } }
$archList=@()
if($Backend -eq 'hip') {
    if(!$RocmRoot -or !(Test-Path -LiteralPath (Join-Path $RocmRoot 'bin/amdhip64_7.dll') -PathType Leaf)) { throw 'HIP packaging requires -RocmRoot containing bin/amdhip64_7.dll' }
    $RocmRoot=(Resolve-Path -LiteralPath $RocmRoot).Path
    $archList=@($HipArchs -split '[;,\s]+' | Where-Object {$_} | Select-Object -Unique)
    if(!$archList.Count) { throw 'HIP packaging requires -HipArchs (for example gfx1200;gfx1201)' }
    foreach($arch in $archList) { if($arch -notmatch '^gfx[0-9a-f]+$') { throw "Invalid HIP architecture: $arch" } }
}
if(!$GgmlSource) {
    $cache=Join-Path (Split-Path ([IO.Path]::GetFullPath($Worker))) 'CMakeCache.txt'
    if(Test-Path -LiteralPath $cache) { $line=Select-String -LiteralPath $cache -Pattern '^STRATA_GGML_DIR:PATH=(.+)$';if($line) {$GgmlSource=$line.Matches[0].Groups[1].Value} }
}
if($GgmlSource -and !(Test-Path -LiteralPath (Join-Path $GgmlSource 'LICENSE') -PathType Leaf)) {throw 'GgmlSource does not contain a license'}
if(!$GgmlSource -and $terminal -eq $poly) {throw 'Supply GgmlSource with the pinned llama.cpp license used to build the worker'}
if($PythonRuntime -and !(Test-Path -LiteralPath (Join-Path $PythonRuntime 'python.exe') -PathType Leaf)) { throw 'PythonRuntime must be a portable Python folder with python.exe and its installed frontend dependencies' }
foreach($dir in @('workers/polystrata','backends/polystrata','tools/polystrata','scripts/windows','licenses','provenance')) { New-Item -ItemType Directory -Path (Join-Path $out $dir) -Force | Out-Null }
$workers=@(,@($Worker,'strata-poly.exe'))
if($VisionWorker) { $workers+=,@($VisionWorker,'strata-vision.exe') }
if($VisionHipWorker) { $workers+=,@($VisionHipWorker,'strata-vision-hip.exe') }
if($Backend -eq 'cuda') {
    foreach($entry in $workers) {
        $destination=Join-Path $out ('workers/polystrata/'+$entry[1])
        Copy-Item -LiteralPath $entry[0] -Destination $destination
        $queue=[Collections.Generic.Queue[string]]::new();$queue.Enqueue($destination);$seen=@{}
        $search=@((Split-Path ([IO.Path]::GetFullPath($entry[0]))))
        if($CudaPath) { $search+=@((Join-Path $CudaPath 'bin'),(Join-Path $CudaPath 'bin/x64')) }
        $search+=$env:PATH.Split(';')
        while($queue.Count) {
            $file=$queue.Dequeue();$imports=& dumpbin /nologo /dependents $file
            if($LASTEXITCODE) { throw "dumpbin failed: $file" }
            foreach($line in $imports) {
                if($line -notmatch '^\s+([\w.+-]+\.dll)\s*$') {continue}
                $dll=$Matches[1]
                if($seen.ContainsKey($dll)) {continue};$seen[$dll]=$true
                if($dll -match '^(api-ms-|ext-ms-)' -or (Test-Path -LiteralPath (Join-Path $env:SystemRoot "System32/$dll"))) {continue}
                $found=$null;foreach($folder in $search) {if($folder -and (Test-Path -LiteralPath (Join-Path $folder $dll) -PathType Leaf)) {$found=Join-Path $folder $dll;break}}
                if(!$found) {throw "Unresolved dependency $dll from $file"}
                $copy=Join-Path $out "workers/polystrata/$dll";Copy-Item -LiteralPath $found -Destination $copy;$queue.Enqueue($copy)
            }
        }
    }
} else {
    $rocmBinSrc=Join-Path $RocmRoot 'bin'
    $rocmDst=Join-Path $out 'workers/polystrata/rocm'
    $rocmBinDst=Join-Path $rocmDst 'bin'
    $rocmKpackDst=Join-Path $rocmDst '.kpack'
    $rocmLicDst=Join-Path $rocmDst 'licenses'
    foreach($dir in @($rocmBinDst,$rocmKpackDst,$rocmLicDst)) { New-Item -ItemType Directory -Path $dir -Force | Out-Null }
    $rocmDllMap=@{}
    foreach($dllFile in Get-ChildItem -LiteralPath $rocmBinSrc -Filter '*.dll' -File) { $rocmDllMap[$dllFile.Name.ToLowerInvariant()]=$dllFile.FullName }
    $queue=[Collections.Generic.Queue[string]]::new()
    foreach($entry in $workers) {
        $destination=Join-Path $out ('workers/polystrata/'+$entry[1])
        Copy-Item -LiteralPath $entry[0] -Destination $destination
        $queue.Enqueue($destination)
    }
    $neededRocm=[Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach($dyn in Get-ChildItem -LiteralPath $rocmBinSrc -Filter 'amd_comgr*.dll' -File) {
        if($neededRocm.Add($dyn.Name.ToLowerInvariant())) { $queue.Enqueue($dyn.FullName) }
    }
    $seenPe=[Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    while($queue.Count) {
        $file=$queue.Dequeue()
        if(!$seenPe.Add($file)) {continue}
        $imports=& dumpbin /nologo /dependents $file
        if($LASTEXITCODE) { throw "dumpbin failed: $file" }
        foreach($line in $imports) {
            if($line -notmatch '^\s+([\w.+-]+\.dll)\s*$') {continue}
            $low=$Matches[1].ToLowerInvariant()
            if($rocmDllMap.ContainsKey($low) -and $neededRocm.Add($low)) { $queue.Enqueue($rocmDllMap[$low]) }
        }
    }
    foreach($low in ($neededRocm | Sort-Object)) {
        Copy-Item -LiteralPath $rocmDllMap[$low] -Destination (Join-Path $rocmBinDst (Split-Path $rocmDllMap[$low] -Leaf))
    }
    # Place amdhip64/amd_comgr + their rocm/bin closure beside strata-poly.exe so Windows loads them before System32 (#468/#461).
    # Keep rocBLAS/hipBLASLt in rocm/bin so they resolve ./rocblas/library, ./hipblaslt/library, and ../.kpack cleanly.
    $topQueue=[Collections.Generic.Queue[string]]::new()
    $topCopied=[Collections.Generic.HashSet[string]]::new([StringComparer]::OrdinalIgnoreCase)
    foreach($pat in @('amdhip64_*.dll','amd_comgr*.dll')) {
        foreach($rootDll in Get-ChildItem -LiteralPath $rocmBinDst -Filter $pat -File) {
            if($topCopied.Add($rootDll.Name.ToLowerInvariant())) { $topQueue.Enqueue($rootDll.FullName) }
        }
    }
    while($topQueue.Count) {
        $file=$topQueue.Dequeue()
        Copy-Item -LiteralPath $file -Destination (Join-Path $out ('workers/polystrata/'+(Split-Path $file -Leaf))) -Force
        $imports=& dumpbin /nologo /dependents $file
        if($LASTEXITCODE) { throw "dumpbin failed: $file" }
        foreach($line in $imports) {
            if($line -notmatch '^\s+([\w.+-]+\.dll)\s*$') {continue}
            $low=$Matches[1].ToLowerInvariant()
            $cand=Join-Path $rocmBinDst $Matches[1]
            if((Test-Path -LiteralPath $cand -PathType Leaf) -and $topCopied.Add($low)) { $topQueue.Enqueue($cand) }
        }
    }
    # Copy rocBLAS and hipBLASLt kernel libraries filtered to the target HIP architectures.
    $rocblasSrc=Join-Path $rocmBinSrc 'rocblas/library'
    if(!(Test-Path -LiteralPath $rocblasSrc -PathType Container)) { throw "Missing rocBLAS library directory: $rocblasSrc" }
    $rocblasDst=Join-Path $rocmBinDst 'rocblas/library'
    [IO.Directory]::CreateDirectory((Get-LongPath $rocblasDst)) | Out-Null
    foreach($item in Get-ChildItem -LiteralPath $rocblasSrc) {
        $m=[regex]::Match($item.Name,'gfx[0-9a-f]+')
        if(!$m.Success -or ($archList -contains $m.Value)) {
            if($item.PSIsContainer) { Copy-LongTree $item.FullName (Join-Path $rocblasDst $item.Name) }
            else { Copy-LongFile $item.FullName (Join-Path $rocblasDst $item.Name) }
        }
    }
    $ltSrc=Join-Path $rocmBinSrc 'hipblaslt/library'
    if(Test-Path -LiteralPath $ltSrc -PathType Container) {
        $ltDst=Join-Path $rocmBinDst 'hipblaslt/library'
        foreach($item in Get-ChildItem -LiteralPath $ltSrc) {
            if($item.PSIsContainer) {
                if($archList -contains $item.Name) {
                    Copy-LongTree $item.FullName (Join-Path $ltDst $item.Name)
                }
            } else {
                $m=[regex]::Match($item.Name,'gfx[0-9a-f]+')
                if(!$m.Success -or ($archList -contains $m.Value)) {
                    Copy-LongFile $item.FullName (Join-Path $ltDst $item.Name)
                }
            }
        }
    }
    $kpackSrc=Join-Path $RocmRoot '.kpack'
    foreach($arch in $archList) {
        $kfile=Join-Path $kpackSrc "blas_lib_$arch.kpack"
        if(!(Test-Path -LiteralPath $kfile -PathType Leaf)) { throw "Missing ROCm kpack for $arch`: $kfile" }
        Copy-Item -LiteralPath $kfile -Destination (Join-Path $rocmKpackDst "blas_lib_$arch.kpack")
    }
    foreach($comp in @('rocblas','rocsolver','hipblas','hipblas-common','hipblaslt','amd_comgr','rocm-core')) {
        $docDir=Join-Path $RocmRoot "share/doc/$comp"
        if(Test-Path -LiteralPath $docDir -PathType Container) {
            foreach($lic in Get-ChildItem -LiteralPath $docDir -Filter 'LICENSE*' -File) {
                Copy-Item -LiteralPath $lic.FullName -Destination (Join-Path $rocmLicDst "$comp-$($lic.Name)")
            }
        }
    }
    $shippedDlls=@(Get-ChildItem -LiteralPath $rocmBinDst -Filter '*.dll' -File | Sort-Object Name | ForEach-Object { "  $($_.Name)" })
    $notice="KVMem PolyStrata Windows HIP package ships unmodified AMD ROCm components (ROCm $RocmVersion, architectures: $($archList -join ', ')):"+"`n`n"+($shippedDlls -join "`n")+"`n"
    [IO.File]::WriteAllText((Join-Path $rocmLicDst 'NOTICE.txt'),$notice,[Text.UTF8Encoding]::new($false))
    $hipToolsDir=Join-Path $terminal 'tools/hip'
    if(Test-Path -LiteralPath $hipToolsDir -PathType Container) {
        foreach($arch in $archList) {
            foreach($tbl in Get-ChildItem -LiteralPath $hipToolsDir -Filter "$arch-hipblaslt-*.txt" -File -ErrorAction SilentlyContinue) {
                $tuningDst=Join-Path $out 'workers/polystrata/tuning'
                New-Item -ItemType Directory -Path $tuningDst -Force | Out-Null
                Copy-Item -LiteralPath $tbl.FullName -Destination (Join-Path $tuningDst $tbl.Name)
            }
        }
    }
}
# Bundle VC++ 2015-2022 redistributable CRT DLLs for both CUDA and HIP packages so fresh Windows hosts need no separate runtime install.
$crtNames=@('msvcp140.dll','msvcp140_1.dll','msvcp140_2.dll','msvcp140_atomic_wait.dll','msvcp140_codecvt_ids.dll','vcruntime140.dll','vcruntime140_1.dll','vcruntime140_threads.dll','concrt140.dll')
$crtSearch=@()
if($env:VCToolsRedistDir) {
    $crtDirs=@(Get-ChildItem -LiteralPath (Join-Path $env:VCToolsRedistDir 'x64') -Filter 'Microsoft.VC*.CRT' -Directory -ErrorAction SilentlyContinue | Sort-Object Name)
    if($crtDirs.Count) { $crtSearch+=$crtDirs[-1].FullName }
}
$crtSearch+=(Join-Path $env:SystemRoot 'System32')
$crtSearch+=$env:PATH.Split(';')
foreach($dll in $crtNames) {
    $found=$null;foreach($folder in $crtSearch) { if($folder -and (Test-Path -LiteralPath (Join-Path $folder $dll) -PathType Leaf)) { $found=Join-Path $folder $dll; break } }
    if(!$found) { throw "Missing VC++ 2015-2022 runtime DLL: $dll" }
    Copy-Item -LiteralPath $found -Destination (Join-Path $out "workers/polystrata/$dll") -Force
    if($Backend -eq 'hip') { Copy-Item -LiteralPath $found -Destination (Join-Path $out "workers/polystrata/rocm/bin/$dll") -Force }
}
function Invoke-CleanPathPolyCheck([string]$Executable,[string[]]$Arguments) {
    $info=New-KVMemProcessInfo $Executable $Arguments
    $cleanPath="$env:SystemRoot\System32;$env:SystemRoot"
    if($Backend -eq 'hip') {
        $rocmDir=Join-Path $out 'workers/polystrata/rocm'
        $cleanPath=(Join-Path $rocmDir 'bin')+[IO.Path]::PathSeparator+$cleanPath
        $info.EnvironmentVariables['ROCM_PATH']=$rocmDir
        $info.EnvironmentVariables['HIP_PATH']=$rocmDir
    }
    $info.EnvironmentVariables['PATH']=$cleanPath
    $info.EnvironmentVariables['CUDA_VISIBLE_DEVICES']='-1'
    $info.EnvironmentVariables['HIP_VISIBLE_DEVICES']='-1'
    $info.EnvironmentVariables['ROCR_VISIBLE_DEVICES']='-1'
    $info.WorkingDirectory=Split-Path $Executable
    $info.RedirectStandardOutput=$true;$info.RedirectStandardError=$true
    $proc=[Diagnostics.Process]::Start($info)
    $outTask=$proc.StandardOutput.ReadToEndAsync();$errTask=$proc.StandardError.ReadToEndAsync()
    try {
        if(!$proc.WaitForExit(30000)) { $proc.Kill(); throw "Clean-PATH check timed out: $Executable" }
        return @{ExitCode=$proc.ExitCode;Stdout=$outTask.Result;Stderr=$errTask.Result}
    } finally { $proc.Dispose() }
}
$polyClean=Invoke-CleanPathPolyCheck (Join-Path $out 'workers/polystrata/strata-poly.exe') @('--help')
if($polyClean.ExitCode -notin @(0,2) -or ($polyClean.Stdout+$polyClean.Stderr) -notmatch 'usage: strata-poly') {
    throw "Packaged strata-poly.exe failed clean-PATH check (exit $($polyClean.ExitCode))"
}
foreach($visionName in @(@($(if($VisionWorker){'strata-vision.exe'}),$(if($VisionHipWorker){'strata-vision-hip.exe'})) | Where-Object {$_})) {
    $visionClean=Invoke-CleanPathPolyCheck (Join-Path $out "workers/polystrata/$visionName") @()
    if($visionClean.ExitCode -notin @(0,2) -or ($visionClean.Stdout+$visionClean.Stderr) -notmatch 'usage: strata-vision') {
        throw "Packaged $visionName failed clean-PATH check (exit $($visionClean.ExitCode))"
    }
}
# The integration serves chat/monitor in the shared console; retain only the old-origin export helper.
$modules=@('serve')
if($terminal -ne $poly) {$modules+=@('strata_control','strata_cli')}
foreach($module in $modules) {
    foreach($file in Get-ChildItem -LiteralPath (Join-Path $terminal $module) -Recurse -File) {
        if($file.FullName -match '[\\/]__pycache__[\\/]' -or $file.Extension -eq '.pyc') {continue}
        if($file.FullName -match '[\\/]serve[\\/]web[\\/]' -and $file.Name -ne 'history-export.html') {continue}
        $relative=$file.FullName.Substring($terminal.Length+1)
        $dest=Join-Path $out "backends/polystrata/$relative"
        New-Item -ItemType Directory -Path (Split-Path $dest) -Force | Out-Null
        Copy-Item -LiteralPath $file.FullName -Destination $dest
    }
}
$consoleInspection = @('scripts/model_health.py', 'scripts/console_hardware.py', 'scripts/console_memory.py', 'scripts/requirements-console.txt')
$consoleInspection += 'scripts/windows_amd_hardware.py', 'scripts/windows_gpu_hardware.py'
$consoleFiles = @('scripts/console_state.py', 'scripts/console_radiance.py', 'scripts/launcher-capabilities.json',
                  'scripts/install-skydive-voice.py',
                  'scripts/check-recall-worker.py', 'scripts/windows/recall-strategy.ps1', 'scripts/windows/start-skydive.ps1')
foreach ($name in '__init__.py', 'config.py', 'keep_bands.py', 'plan.py', 'export.py', 'systemd.py', 'worker.py', 'recall.py', 'skydive.py', 'working_set_pins.py', 'update_check.py') {
    $consoleFiles += 'scripts/launcher/' + $name
}
foreach ($name in '__init__.py', 'gateway.py', 'live_compact.py', 'failure_evidence.py', 'usage.py') {
    $consoleFiles += 'scripts/plugins/' + $name
}
foreach ($name in '__init__.py', 'reader.py', 'schema.py', 'layouts.py', 'formats.py', 'framing.py', 'file_io.py', 'LICENSE', 'PROVENANCE.json') {
    $consoleInspection += 'scripts/model_health_ninfer/' + $name
}
foreach($relative in (@('tools/polystrata/server.py','tools/polystrata/assets.py','scripts/local-console.py','scripts/console_chat.py','scripts/speculative-capabilities.json',
 'scripts/windows/start-backend.ps1','scripts/windows/start-polystrata.ps1','scripts/windows/native-process.ps1',
 'scripts/windows/query-scoring.ps1', 'scripts/windows/token-settings.ps1','scripts/windows/start-ui.ps1','scripts/windows/describe-launch-json.ps1',
 'scripts/windows/select-model.ps1','START-HERE-CN.bat','START-HERE-EN.bat','START-SKYDIVE-CN.bat','START-SKYDIVE-EN.bat','backends/versions.json') + $consoleInspection + $consoleFiles)) {
    $dest=Join-Path $out $relative;New-Item -ItemType Directory -Path (Split-Path $dest) -Force | Out-Null
    if((Test-Path -LiteralPath $dest) -and (Get-FileHash -LiteralPath $dest).Hash -ne (Get-FileHash -LiteralPath (Join-Path $root $relative)).Hash) {throw "Conflicting common package file: $relative"}
    Copy-Item -LiteralPath (Join-Path $root $relative) -Destination $dest
}
foreach($file in Get-ChildItem -LiteralPath (Join-Path $root 'ui/monitor') -Recurse -File) {
    $relative=$file.FullName.Substring($root.Length+1);$dest=Join-Path $out $relative
    New-Item -ItemType Directory -Path (Split-Path $dest) -Force | Out-Null
    if((Test-Path -LiteralPath $dest) -and (Get-FileHash -LiteralPath $dest).Hash -ne (Get-FileHash -LiteralPath $file.FullName).Hash) {throw "Conflicting common UI file: $relative"}
    Copy-Item -LiteralPath $file.FullName -Destination $dest
}
New-Item -ItemType Directory -Path (Join-Path $out 'backends/polystrata/tools') -Force | Out-Null
foreach($name in @('strata_tokenizer.py','gguf_reader.py')) { Copy-Item -LiteralPath (Join-Path $terminal "tools/$name") -Destination (Join-Path $out "backends/polystrata/tools/$name") }
$draftVocab=Join-Path $terminal 'data/draft_vocab.bin'
if(Test-Path -LiteralPath $draftVocab -PathType Leaf) {
    $vocabDir=Join-Path $out 'backends/polystrata/data'
    New-Item -ItemType Directory -Force -Path $vocabDir | Out-Null
    Copy-Item -LiteralPath $draftVocab -Destination $vocabDir
}
Copy-Item -LiteralPath (Join-Path $terminal 'requirements.txt') -Destination (Join-Path $out 'backends/polystrata/requirements.txt')
Copy-Item -LiteralPath (Join-Path $poly 'LICENSE') -Destination (Join-Path $out 'licenses/PolyStrata-LICENSE.txt')
if($Backend -eq 'cuda') {
    $sealSource=Join-Path $poly 'engine/src/poly/sealkv'
    Copy-Item -LiteralPath (Join-Path $sealSource 'LICENSE') -Destination (Join-Path $out 'licenses/SealKV-Apache-2.0.txt')
    Copy-Item -LiteralPath (Join-Path $sealSource 'NOTICE') -Destination (Join-Path $out 'licenses/SealKV-NOTICE.txt')
}
Copy-Item -LiteralPath (Join-Path $root 'README.md') -Destination (Join-Path $out 'licenses/KVMem-README.md')
if($GgmlSource) { Copy-Item -LiteralPath (Join-Path $GgmlSource 'LICENSE') -Destination (Join-Path $out 'licenses/llama.cpp-MIT.txt') }
if($Backend -eq 'cuda' -and $CudaPath -and (Test-Path -LiteralPath (Join-Path $CudaPath 'EULA.txt') -PathType Leaf)) { Copy-Item -LiteralPath (Join-Path $CudaPath 'EULA.txt') -Destination (Join-Path $out 'licenses/CUDA-EULA.txt') }
if($PythonRuntime) {
    Copy-LongTree $PythonRuntime (Join-Path $out 'runtime/python')
    & (Join-Path $out 'runtime/python/python.exe') -I -c "import numpy,jinja2,regex,yaml,PIL,psutil,sqlite3; print('frontend dependencies available')"
    if($LASTEXITCODE) { throw 'Relocated Python runtime or frontend dependencies failed validation' }
}
if($ValidationReport) { Copy-Item -LiteralPath $ValidationReport -Destination (Join-Path $out $(if($ComponentOnly){'provenance/polystrata-validation.json'}else{'provenance/validation.json'})) }
if($ComponentOnly) { Write-Output "Added PolyStrata component: $out";return }
if($Version) {
    $trimmedVersion = $Version.Trim()
    if(-not $trimmedVersion -or $trimmedVersion -notmatch '^[0-9][A-Za-z0-9.+_-]{0,63}$') { throw "Invalid -Version value: $Version" }
    [IO.File]::WriteAllText((Join-Path $out 'VERSION'), $trimmedVersion + "`n", [Text.UTF8Encoding]::new($false))
} else {
    Copy-Item -LiteralPath (Join-Path $root 'VERSION') -Destination (Join-Path $out 'VERSION')
}
Copy-LongTree $ChatUiDir (Join-Path $out 'ui/dist')
$inklingConcurrency = 1
$inklingRetained = 1
$inklingDraft = $false
$inklingDraftBatch = $false
$inklingVision = $false
$inklingQ4 = $false
$inklingDraftQ8 = $false
$draftVocabSupported = $false
$batchCapSupported = $false
$batchMtpKv = @()
try {
    $capRun = Invoke-CleanPathPolyCheck (Join-Path $out 'workers/polystrata/strata-poly.exe') @('--kvmem-capabilities')
    if ($capRun.ExitCode -eq 0) {
        $properties = ($capRun.Stdout | ConvertFrom-Json).PSObject.Properties
        if ($properties['inkling2_multi_session'] -and $properties['inkling2_multi_session'].Value -eq $true) {
            $inklingConcurrency = 8
            $inklingRetained = 16
        }
        if ($Backend -eq 'cuda') {
            if ($properties['model_kv_formats']) {
                $formats = $properties['model_kv_formats'].Value.PSObject.Properties['inkling2_loop']
                $inklingQ4 = $formats -and ($formats.Value -contains 'q4_0')
            }
            if ($properties['qwen4_batch_mtp'] -and $properties['qwen4_batch_mtp'].Value -eq $true) {
                $batchMtpKv = @('q8_0')
                if ($properties['qwen4_batch_mtp_kv_formats'] -and
                    $properties['qwen4_batch_mtp_kv_formats'].Value -contains 'nvfp4') { $batchMtpKv += 'nvfp4' }
            }
        }
        $inklingDraft = $properties['inkling2_dspark'] -and $properties['inkling2_dspark'].Value -eq $true
        $inklingDraftQ8 = $properties['inkling2_dspark_q8'] -and $properties['inkling2_dspark_q8'].Value -eq $true
        $draftVocabSupported = $properties['qwen4_draft_vocab_file'] -and $properties['qwen4_draft_vocab_file'].Value -eq $true
        $batchCapSupported = $properties['qwen4_batch_mtp_cap'] -and $properties['qwen4_batch_mtp_cap'].Value -eq $true
        $inklingDraftBatch = $properties['inkling2_dspark_batch'] -and $properties['inkling2_dspark_batch'].Value -eq $true
        $inklingVision = $properties['inkling2_vision'] -and $properties['inkling2_vision'].Value -eq $true
    }
} catch {
    # Older workers may not expose capabilities.
}
$resolvedTarget=if($Target){$Target}elseif($Backend -eq 'hip'){'windows-x64-amd-polystrata'}else{'windows-x64-nvidia-polystrata'}
$inklingPlatform=if($Backend -eq 'hip'){'windows-hip'}else{'windows-cuda'}
$polyKv=@('f16','q8_0','int8','int8k')
if($Backend -eq 'cuda') { $polyKv+=@('fp8','nvfp4') }
$inklingKv=if($Backend -eq 'hip'){@('f16','q8_0')}else{@('f16','fp8','q8_0')}
if ($inklingQ4) { $polyKv += 'q4_0'; $inklingKv += 'q4_0' }
$visionWorkers=@(@($(if($VisionWorker){'strata-vision.exe'}),$(if($VisionHipWorker){'strata-vision-hip.exe'})) | Where-Object {$_})
$manifest=@{backend='polystrata';gpu_backend=$Backend;target=$resolvedTarget;architecture='qwen35moe';architectures=@('qwen35moe','gemma4','inkling2_loop','inkling2','qwen4exp');models_included=$false;offline_python_included=[bool]$PythonRuntime;
    source=(Get-Content -LiteralPath (Join-Path $root 'backends/versions.json') -Raw|ConvertFrom-Json).polystrata;
    capability_scope=@{gpu_count=1;kv=$polyKv;max_concurrency=8;solo_mtp_drafts=@(0..3);batch_mtp=($batchMtpKv.Count -gt 0);qwen4_batch_mtp_kv_formats=$batchMtpKv;
        qwen4_batch_mtp_cap=$batchCapSupported;qwen4_draft_vocab_file=$draftVocabSupported;
        bundled_draft_vocab=($draftVocabSupported -and (Test-Path -LiteralPath $draftVocab -PathType Leaf));
        inkling2=@{platform=$inklingPlatform;dspark_q8=$inklingDraftQ8;kv=$inklingKv;max_concurrency=$inklingConcurrency;max_retained_sessions=$inklingRetained;vision=$inklingVision;speculative_decoding=$inklingDraft;batch_mtp=$inklingDraftBatch}};
    validation='provenance/validation.json records configurations actually qualified; packaging alone is not runtime qualification'}
if($inklingQ4) { $manifest.capability_scope.inkling2.q4_0=@{max_concurrency=1;minimum_sm=80;flash=$true} }
if($visionWorkers.Count) { $manifest.vision_workers=@($visionWorkers) }
if($Backend -eq 'hip') { $manifest.hip_archs=$archList; if($RocmVersion) { $manifest.rocm_version=$RocmVersion } }
elseif($CudaArchs) { $manifest.cuda_archs=@($CudaArchs -split '[;,\s]+' | Where-Object {$_}) }
$manifest|ConvertTo-Json -Depth 10|Set-Content -LiteralPath (Join-Path $out 'BUILD-INFO.json') -Encoding utf8
$outLong=(Get-LongPath $out).TrimEnd('\')
$hashes=foreach($file in ([IO.Directory]::EnumerateFiles($outLong,'*',[IO.SearchOption]::AllDirectories)|Sort-Object)) { (Get-LongFileSha256 $file)+'  '+$file.Substring($outLong.Length+1).Replace('\','/') }
[IO.File]::WriteAllText((Join-Path $out 'SHA256SUMS'),($hashes -join "`n")+"`n",[Text.UTF8Encoding]::new($false))
Write-Output "Prepared PolyStrata package: $out"

# Read only the bounded v3 directory. Leave unsupported formats and corrupt
# files to the usual inspector/worker, and never infer the model from its name.
function Get-KVMemGlimmerComponents([string]$Model) {
    $reader = $null
    try {
        $path = (Resolve-Path -LiteralPath $Model -ErrorAction Stop).ProviderPath
        $reader = [IO.BinaryReader]::new([IO.File]::OpenRead($path))
        if ([BitConverter]::ToString($reader.ReadBytes(8)) -ne '4E-49-4E-46-45-52-00-03') { return }
        $size = $reader.ReadUInt64()
        if (!$size -or $size -gt 16MB -or $reader.BaseStream.Length -lt (32 + $size)) { return }
        $reader.BaseStream.Position = 32
        $raw = $reader.ReadBytes([int]$size)
        if ($raw.Length -ne $size) { return }
        $json = [Text.Encoding]::UTF8.GetString($raw)
        if (!$json.Contains('MuseGlimmerForCausalLM')) { return }
        $components = ($json | ConvertFrom-Json -ErrorAction Stop).components
        if (Test-KVMemGlimmerComponent $components text MuseGlimmerForCausalLM) {
            return $components
        }
    } catch { return }
    finally { if ($reader) { $reader.Dispose() } }
}

function Test-KVMemGlimmerComponent($Components, [string]$Name, [string]$Architecture) {
    try {
        $names = $Components.$Name.config.architectures
        return ($names -is [array] -and $names.Count -eq 1 -and $names[0] -ceq $Architecture)
    } catch { return $false }
}

# Windows PowerShell 5.1 loses embedded quotes with native @args invocation.
# Encode argv using the Windows CRT rules and launch without cmd.exe/a shell.
function Resolve-KVMemWorkerArgs([System.Collections.IDictionary]$BoundParameters, [string[]]$Tail) {
    $arguments = @()
    if ($BoundParameters.ContainsKey('WorkerArgsFile')) {
        if ($BoundParameters.ContainsKey('WorkerArgs') -or $Tail.Count) {
            throw 'Use either -WorkerArgs or -WorkerArgsFile, not both'
        }
        $path = $BoundParameters['WorkerArgsFile']
        if (!$path -or !(Test-Path -LiteralPath $path -PathType Leaf)) {
            throw 'WorkerArgsFile must be an existing UTF-8 JSON file'
        }
        try {
            # A property preserves empty/singleton arrays in Windows PowerShell 5.1.
            $payload = ConvertFrom-Json -InputObject ('{"argv":' + [IO.File]::ReadAllText((Resolve-Path -LiteralPath $path).Path) + '}')
        } catch { throw 'WorkerArgsFile must contain a JSON array of strings' }
        if (@($payload.PSObject.Properties).Count -ne 1 -or $payload.argv -isnot [array]) {
            throw 'WorkerArgsFile must contain a JSON array of strings'
        }
        foreach ($value in $payload.argv) {
            if ($value -isnot [string] -or $value.Contains([string][char]0)) {
                throw 'WorkerArgsFile must contain strings without NUL characters'
            }
        }
        $arguments = @($payload.argv)
    } else {
        if ($Tail.Count -and !$BoundParameters.ContainsKey('WorkerArgs')) {
            throw 'Unexpected arguments: use named launcher settings, or put native options last after -WorkerArgs'
        }
        if ($BoundParameters.ContainsKey('WorkerArgs')) { $arguments += @($BoundParameters['WorkerArgs']) }
        # -File binds only the first value of a named string[]; collect its tail
        # explicitly instead of letting it bind to Model/StageLayers/other fields.
        $arguments += $Tail
    }
    foreach ($value in $arguments) {
        if ($null -eq $value -or $value.Contains([string][char]0)) {
            throw 'WorkerArgs must contain strings without NUL characters'
        }
    }
    return ,$arguments
}

function ConvertTo-KVMemArgument([AllowEmptyString()][string]$Value) {
    '"' + [regex]::Replace([regex]::Replace($Value, '(\\*)"', '$1$1\"'), '(\\+)$', '$1$1') + '"'
}

function Get-KVMemPeGpuBackend([string]$Executable) {
    $stream = $null
    try {
        if (!$Executable -or !(Test-Path -LiteralPath $Executable -PathType Leaf)) { return '' }
        $stream = [IO.File]::OpenRead($Executable)
        if ($stream.Length -lt 64) { return '' }
        $reader = [IO.BinaryReader]::new($stream)
        if ($reader.ReadUInt16() -ne 0x5A4D) { return '' }
        $stream.Position = 60
        $peOff = $reader.ReadUInt32()
        if ($peOff -lt 64 -or ($peOff + 24) -gt $stream.Length) { return '' }
        $stream.Position = $peOff
        if ($reader.ReadUInt32() -ne 0x00004550) { return '' }
        $null = $reader.ReadUInt16()
        $numSections = $reader.ReadUInt16()
        $stream.Position = $peOff + 20
        $optSize = $reader.ReadUInt16()
        if ($numSections -eq 0 -or $numSections -gt 128 -or $optSize -lt 120 -or $optSize -gt 4096) { return '' }
        $stream.Position = $peOff + 24
        $optMagic = $reader.ReadUInt16()
        $ddOff = if ($optMagic -eq 0x20B) { 112 } elseif ($optMagic -eq 0x10B) { 96 } else { return '' }
        if ($ddOff + 16 -gt $optSize) { return '' }
        $stream.Position = $peOff + 24 + $ddOff + 8
        $impRva = $reader.ReadUInt32()
        if ($impRva -eq 0) { return '' }
        $sections = @()
        $stream.Position = $peOff + 24 + $optSize
        for ($i = 0; $i -lt $numSections; $i++) {
            $stream.Position = $peOff + 24 + $optSize + ($i * 40) + 8
            $vSize = $reader.ReadUInt32()
            $vRva = $reader.ReadUInt32()
            $rawSize = $reader.ReadUInt32()
            $rawPtr = $reader.ReadUInt32()
            $span = if ($vSize -gt $rawSize) { $vSize } else { $rawSize }
            $sections += ,@($vRva, $span, $rawPtr, $rawSize)
        }
        $rvaToOff = {
            param([uint32]$rva)
            foreach ($s in $sections) {
                if ($rva -ge $s[0] -and $rva -lt ($s[0] + $s[1])) {
                    $delta = $rva - $s[0]
                    if ($delta -lt $s[3]) { return [int64]($s[2] + $delta) }
                }
            }
            return [int64]-1
        }
        $impOff = & $rvaToOff $impRva
        if ($impOff -lt 0) { return '' }
        $hasHip = $false; $hasCuda = $false
        for ($i = 0; $i -lt 512; $i++) {
            $descOff = $impOff + ($i * 20)
            if (($descOff + 20) -gt $stream.Length) { break }
            $stream.Position = $descOff
            $il = $reader.ReadUInt32(); $ts = $reader.ReadUInt32(); $fc = $reader.ReadUInt32()
            $nameRva = $reader.ReadUInt32(); $ft = $reader.ReadUInt32()
            if ($il -eq 0 -and $ts -eq 0 -and $fc -eq 0 -and $nameRva -eq 0 -and $ft -eq 0) { break }
            if ($nameRva -eq 0) { continue }
            $nameOff = & $rvaToOff $nameRva
            if ($nameOff -lt 0 -or $nameOff -ge $stream.Length) { continue }
            $stream.Position = $nameOff
            $buf = $reader.ReadBytes([Math]::Min(256, [int]($stream.Length - $nameOff)))
            $nul = [Array]::IndexOf($buf, [byte]0)
            $len = if ($nul -ge 0) { $nul } else { $buf.Length }
            $dll = [Text.Encoding]::ASCII.GetString($buf, 0, $len).ToLowerInvariant()
            if ($dll -like 'amdhip64*' -or $dll -like 'hipblas*') { $hasHip = $true }
            elseif ($dll -like 'cublas64_*' -or $dll -like 'cudart64_*' -or $dll -eq 'nvcuda.dll') { $hasCuda = $true }
        }
        if ($hasHip -and !$hasCuda) { return 'hip' }
        if ($hasCuda -and !$hasHip) { return 'cuda' }
        return ''
    } catch { return '' }
    finally { if ($stream) { $stream.Dispose() } }
}

function New-KVMemProcessInfo([string]$Binary, [string[]]$Arguments) {
    $info = New-Object System.Diagnostics.ProcessStartInfo
    $info.FileName = $Binary
    $info.UseShellExecute = $false
    $info.Arguments = (($Arguments | ForEach-Object { ConvertTo-KVMemArgument $_ }) -join ' ')
    # Standalone launch scripts also use the unified package's shared CUDA DLLs.
    # This affects only the child process; no machine/user PATH is changed.
    $cudaRuntime = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../runtime/cuda'))
    if (Test-Path -LiteralPath $cudaRuntime -PathType Container) {
        $info.EnvironmentVariables['PATH'] = $cudaRuntime + ';' + $info.EnvironmentVariables['PATH']
    }
    $rocmRuntime = [IO.Path]::GetFullPath((Join-Path $PSScriptRoot '../../runtime/rocm'))
    $rocmBin = Join-Path $rocmRuntime 'bin'
    if (Test-Path -LiteralPath (Join-Path $rocmBin 'amdhip64_7.dll') -PathType Leaf) {
        $info.EnvironmentVariables['PATH'] = $rocmBin + ';' + $info.EnvironmentVariables['PATH']
        if (!$info.EnvironmentVariables.ContainsKey('ROCM_PATH') -or !$info.EnvironmentVariables['ROCM_PATH']) {
            $info.EnvironmentVariables['ROCM_PATH'] = $rocmRuntime
        }
        if (!$info.EnvironmentVariables.ContainsKey('HIP_PATH') -or !$info.EnvironmentVariables['HIP_PATH']) {
            $info.EnvironmentVariables['HIP_PATH'] = $rocmRuntime
        }
    }
    return $info
}

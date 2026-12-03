# Consume token overrides in native argv order before normalization. Emit only the
# final canonical values, so a trailing raw option cannot undo the launch plan.
function Resolve-KVMemTokenOverrides([string]$Backend, [string[]]$Arguments,
    [int]$Context, [int]$Prefill, [int]$BlockTokens) {
    $values = @{Context=$Context; Prefill=$Prefill; BlockTokens=$BlockTokens}
    $aliases = @{}
    if ($Backend -eq 'ninfer') {
        $aliases = @{'--max-context'='Context'; '--prefill-chunk'='Prefill'}
    } elseif ($Backend -eq 'llamacpp') {
        $aliases = @{'-c'='Context'; '--ctx-size'='Context'; '-b'='Prefill'; '--batch-size'='Prefill'; '--kvmem-block-tokens'='BlockTokens'}
    }
    if (!$aliases.Count) { $values.WorkerArgs=$Arguments; return $values }
    # Zero-value options from the pinned native parsers (serve_options.cpp,
    # llama-kvmem-server.cpp, kvmem-server-options.h and cli_options.h).
    # All other native options take one value. Keep that value opaque, even
    # when it starts with '-' or contains '='. Update this list with backend CLI changes.
    $switches = @('--help','-h','--kvmem','--no-kvmem','--kvmem-lrfu','--no-kvmem-lrfu')
    if ($Backend -eq 'ninfer') {
        $switches += @(
            '--version','--models-autoload','--no-models-autoload','--kvmem-verify-transfers',
            '--fast-prefill-kernel','--use-alt-prefix-caching','--use-original-prefix-caching',
            '--disk-kv-restore','--disk-kv-directstorage','--release-diverged-checkpoints',
            '--concurrent-prefill','--recover-invariant-failures','--thorough-admission-search',
            '--recency-eviction','--value-aware-demote','--kv-lease-growth','--auto-long-anchors',
            '--branch-anchors','--no-endpoint-anchors','--tensor-parallel','--ngram-native-sessions',
            '--vision','--vision-cpu','--no-cuda-graph','--no-prefix-reuse','--lenient-assistant-history',
            '--lenient-image-detail','--derive-session-keys','--auto-save-evicted','--auto-prefix-grid',
            '--lm-head-draft','--full-draft-head','--adaptive-mtp','--lm-head-q4','--lm-head-q6',
            '--embedding-q4','--embedding-q6','--mtp-experts-q4','--gdn-state-fp16','--rope-yarn',
            '--wddm-evictable-budget','--model-suspend','--no-auto-resume','--mlp-a8-decode',
            '--no-prefill-a8','--nvfp4-w4a8-int','--nvfp4-w4a16','--prefill-cublas',
            '--no-prefill-cublas-projections','--no-thinking','--preserve-thinking','--cors',
            '--no-webui','--webui-mcp-proxy','--structured-output','--unconstrained-response-format',
            '--assistant-prefill','--usage-chunk-choice','--greedy','--post-thinking'
        )
    } else {
        $switches += @(
            '--usage','--mmproj-offload','--no-mmproj-offload','--no-ui','--no-webui','--ui','--webui',
            '--kvmem-harvest-v','--jinja','--no-jinja','--enable-thinking','--no-think','--metrics',
            '--kvmem-trace','--no-kvmem-trace','--list-devices','--mmap','--no-mmap','--mlock'
        )
    }
    $remaining = [Collections.Generic.List[string]]::new()
    for ($i=0; $i -lt $Arguments.Count; $i++) {
        $parts = $Arguments[$i] -split '=', 2
        $flag = $parts[0]
        if ($aliases.Keys -cnotcontains $flag) {
            $remaining.Add($Arguments[$i])
            if ($parts.Count -eq 1 -and $switches -cnotcontains $flag -and $i+1 -lt $Arguments.Count) {
                $i++; $remaining.Add($Arguments[$i])
            }
            continue
        }
        if ($parts.Count -eq 2) { $raw=$parts[1] }
        else {
            if ($i+1 -ge $Arguments.Count) { throw "$flag requires an integer value" }
            $i++; $raw=$Arguments[$i]
        }
        $key=$aliases[$flag]; $value=0
        $minimum=if ($Backend -eq 'ninfer' -and $key -eq 'Prefill') { 0 } else { 1 }
        if (![int]::TryParse($raw, [ref]$value) -or $value -lt $minimum) {
            throw "$flag requires an integer in [$minimum, 2147483647]"
        }
        $values[$key]=$value
    }
    $values.WorkerArgs=$remaining.ToArray()
    return $values
}

function Resolve-KVMemPrefill([long]$Prefill, [long]$Reserve, [int]$Alignment) {
    $effective = [long][Math]::Floor([Math]::Min($Prefill,$Reserve)/$Alignment)*$Alignment
    if ($effective -lt $Alignment) { throw "Prefill and Reserve must allow at least $Alignment prefill tokens" }
    return $effective
}

function Resolve-KVMemAutoKeepTokens([long]$Budget, [int]$Block) {
    if ($Block -le 0) { throw 'BlockTokens must be positive' }
    if ($Budget -lt (2L * $Block) -or ($Budget % $Block) -ne 0) {
        throw "Budget must be block-aligned and at least $(2L * $Block) tokens"
    }
    $budgetBlocks = [long]($Budget / $Block)
    $onePct = [long][Math]::Floor(($Budget + 99L) / 100L)
    $rawTokens = [Math]::Min(2048L, [Math]::Max(1024L, $onePct))
    $rawBlocks = [long][Math]::Floor(($rawTokens + $Block - 1L) / $Block)
    $capBlocks = [Math]::Max(1L, [long][Math]::Floor($budgetBlocks / 4L))
    return [long]([Math]::Min($rawBlocks, $capBlocks) * $Block)
}

function Resolve-KVMemKeepBands([long]$Budget, [int]$Block, $RequestedSink, $RequestedRecent) {
    $autoTokens = Resolve-KVMemAutoKeepTokens $Budget $Block
    $resolveOne = {
        param([string]$name, $requested)
        if ($null -eq $requested -or [long]$requested -eq 0L) {
            return @{ tokens = $autoTokens; source = 'auto' }
        }
        $value = [long]$requested
        if ($value -lt 0L) { throw "$name must be nonnegative" }
        $aligned = [long][Math]::Floor(($value + $Block - 1L) / $Block) * $Block
        return @{ tokens = $aligned; source = 'explicit' }
    }
    $sink = & $resolveOne 'SinkTokens' $RequestedSink
    $recent = & $resolveOne 'RecentTokens' $RequestedRecent
    if (($sink.tokens + $recent.tokens) -gt $Budget) {
        throw "SinkTokens + RecentTokens need $($sink.tokens + $recent.tokens) tokens after alignment; effective Budget is $Budget"
    }
    return @{
        sink_tokens = $sink.tokens
        recent_tokens = $recent.tokens
        sink_source = $sink.source
        recent_source = $recent.source
    }
}

function New-KVMemTokenPlan($Requested, $Effective, [int]$Block, $Sources=@{}) {
    $adjustments = [Collections.Generic.List[object]]::new()
    foreach ($key in $Effective.Keys) {
        if ($key -in @('SinkTokens','RecentTokens') -and $Sources -and $Sources[$key] -eq 'auto') {
            continue
        }
        if ($Requested[$key] -ne $Effective[$key]) {
            $reason=if ($key -eq 'Prefill') { 'prefill alignment and Reserve limit' } else { "alignment to $Block tokens" }
            $adjustments.Add(@{parameter=$key; requested=$Requested[$key]; effective=$Effective[$key]; reason=$reason})
        }
    }
    return @{requested=$Requested; effective=$Effective; sources=$Sources; block_tokens=$Block; adjustments=@($adjustments.ToArray())}
}

# Resolve the public launch plan before either preview or process creation.
function Resolve-KVMemTokenSettings([string]$Backend, [int]$BlockTokens,
    [long]$Budget, [long]$Reserve, [long]$Prefill, [long]$SinkTokens, [long]$RecentTokens, [long]$Context,
    [string]$RecallStrategy='legacy', $ExplicitParameters=@{}) {
    $block = if ($Backend -eq 'ninfer') { 64 } else { $BlockTokens }
    $minBudget = 2L * $block
    $reqSink = if ($ExplicitParameters.ContainsKey('SinkTokens')) { $SinkTokens } else { $null }
    $reqRecent = if ($ExplicitParameters.ContainsKey('RecentTokens')) { $RecentTokens } else { $null }
    $requested = [ordered]@{Budget=$Budget; Reserve=$Reserve; SinkTokens=$reqSink; RecentTokens=$reqRecent; Prefill=$Prefill; Context=$Context}
    $values = [ordered]@{Budget=$Budget; Reserve=$Reserve; SinkTokens=$reqSink; RecentTokens=$reqRecent; Prefill=$Prefill; Context=$Context}
    if ($RecallStrategy -eq 'layerwise') {
        if ($Backend -eq 'ninfer') {
            $values.Budget = [long][Math]::Floor($Budget/$block)*$block
            $values.Reserve = [long][Math]::Floor($Reserve/$block)*$block
            if ($values.Budget -lt $minBudget -or $values.Reserve -lt $block) {
                throw "Layerwise Budget must allow at least $minBudget tokens and Reserve at least $block tokens after alignment"
            }
        } elseif ($Budget -lt $minBudget -or $Budget % $block -or $Reserve -lt $block -or $Reserve % $block) {
            throw "Layerwise Budget (>= $minBudget) and Reserve (>= $block) require block alignment"
        }
    } else {
        $values.Budget = [long][Math]::Floor($Budget / $block) * $block
        $values.Reserve = [long][Math]::Floor($Reserve / $block) * $block
        if ($values.Budget -lt $minBudget) { throw "Budget must retain at least $minBudget tokens after alignment" }
        if ($values.Reserve -lt $block) { throw "Reserve must retain at least $block tokens after alignment" }
    }
    $bands = Resolve-KVMemKeepBands $values.Budget $block $reqSink $reqRecent
    $values.SinkTokens = $bands.sink_tokens
    $values.RecentTokens = $bands.recent_tokens
    $sources = [ordered]@{SinkTokens=$bands.sink_source; RecentTokens=$bands.recent_source}
    if ($values.Budget + $values.Reserve -gt $Context) { throw 'Budget + Reserve must fit Context after alignment' }
    if ($RecallStrategy -eq 'layerwise') {
        if ($Backend -eq 'ninfer') {
            $requestedPrefill = if ($Prefill -eq 0) { 1024 } else { $Prefill }
            $values.Prefill = Resolve-KVMemPrefill $requestedPrefill $values.Reserve $block
        } elseif ($Prefill -le 0) {
            throw 'Layerwise Prefill must be positive'
        }
    } else {
        if ($Backend -in @('ninfer','polystrata')) {
            # Native ninfer's zero sentinel selects 1024 before applying the KVMem R limit.
            if ($Backend -eq 'ninfer' -and $Prefill -eq 0) { $Prefill=1024 }
            $alignment=if ($Backend -eq 'ninfer') { 128 } else { 1 }
            $values.Prefill = Resolve-KVMemPrefill $Prefill $values.Reserve $alignment
        }
    }
    return New-KVMemTokenPlan $requested $values $block $sources
}

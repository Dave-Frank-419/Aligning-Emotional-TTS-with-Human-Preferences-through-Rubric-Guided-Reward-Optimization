[CmdletBinding(DefaultParameterSetName='Rückgabe')]
param(
    [Parameter(Mandatory=$true,Position=0,ParameterSetName='Rückgabe')][string]$Archive,
    [Parameter(Mandatory=$true,Position=1,ParameterSetName='Rückgabe')][ValidatePattern('^[0-9a-fA-F]{64}$')][string]$Sha256,
    [Parameter(ParameterSetName='Rückgabe')][string]$ParityDecision,
    [Parameter(ParameterSetName='Rückgabe')][string]$ReplayDecision,
    [Parameter(ParameterSetName='Rückgabe')][string]$CheckedCache,
    [Parameter(Mandatory=$true,ParameterSetName='Referenzen')][switch]$Referenzstatus,
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [Parameter(Mandatory=$true,ParameterSetName='Rückgabe')][string]$Output
)
$ErrorActionPreference = 'Stop'
$process = [System.Diagnostics.Process]::GetCurrentProcess()
$oldPriority = $process.PriorityClass
$savedEnv = @{}
$settings = @{ CUDA_VISIBLE_DEVICES='-1'; OMP_NUM_THREADS='1'; MKL_NUM_THREADS='1'; OPENBLAS_NUM_THREADS='1'; NUMEXPR_NUM_THREADS='1'; PYTHONDONTWRITEBYTECODE='1'; PYTHONUTF8='1'; HF_HUB_OFFLINE='1' }
try {
    $process.PriorityClass = 'Idle'
    foreach ($k in $settings.Keys) {
        $savedEnv[$k] = [Environment]::GetEnvironmentVariable($k, 'Process')
        [Environment]::SetEnvironmentVariable($k, $settings[$k], 'Process')
    }
    $project = (Resolve-Path -LiteralPath $ProjectRoot).Path
    $savedEnv['EMPHASIS_PROJECT_ROOT'] = [Environment]::GetEnvironmentVariable('EMPHASIS_PROJECT_ROOT','Process')
    [Environment]::SetEnvironmentVariable('EMPHASIS_PROJECT_ROOT',$project,'Process')
    $python = Join-Path $project '.venv/Scripts/python.exe'
    if ($Referenzstatus) {
        $opts = @('-B',(Join-Path $PSScriptRoot 'stop2.py'),'--referenzstatus')
    } else {
        $opts = @('-B',(Join-Path $PSScriptRoot 'stop2.py'),'--archive',(Resolve-Path -LiteralPath $Archive).Path,'--sha256',$Sha256.ToLowerInvariant(),'--output',[IO.Path]::GetFullPath($Output))
    }
    if ($ParityDecision) { $opts += @('--parity-decision',(Resolve-Path -LiteralPath $ParityDecision).Path) }
    if ($CheckedCache) { $opts += @('--checked-cache',(Resolve-Path -LiteralPath $CheckedCache).Path) }
    if ($ReplayDecision) { $opts += @('--replay-decision',(Resolve-Path -LiteralPath $ReplayDecision).Path) }
    & $python @opts
    $outcome = $LASTEXITCODE
} finally {
    foreach ($k in $savedEnv.Keys) { [Environment]::SetEnvironmentVariable($k,$savedEnv[$k],'Process') }
    $process.PriorityClass = $oldPriority
}
exit $outcome

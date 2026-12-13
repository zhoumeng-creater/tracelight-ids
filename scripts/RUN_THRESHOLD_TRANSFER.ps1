[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [string]$Python='python',
    [string]$Prepared,
    [string]$Resume,
    [switch]$Paths,
    [switch]$Edge,
    [switch]$Union48,
    [string]$MeanArchive,
    [switch]$Trajectory,
    [switch]$PreflightOnly
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$project=(Resolve-Path -LiteralPath $ProjectRoot).Path
$exe=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$arguments=@('-B','-X','utf8','-m','workflows.threshold_study','--project-root',$project)
if ($Trajectory) {
    $arguments+='--trajectory'
    if (-not $Resume -and -not $PreflightOnly -and (Get-ChildItem -LiteralPath (Join-Path $project '实验归档') -Directory -Filter 'trajectory-*')) {
        throw 'Check receipt.json for the previous trajectory run. Use -Resume for an interrupted run.'
    }
}
if ($Paths) { $arguments+='--paths' }
if ($Edge) { $arguments+='--edge' }
if ($Union48) { $arguments+='--union' }
if ($MeanArchive) { $arguments+=@('--mean48',(Resolve-Path -LiteralPath $MeanArchive).Path) }
if ($Prepared) { $arguments+=@('--prepared',(Resolve-Path -LiteralPath $Prepared).Path) }
if ($Resume) { $arguments+=@('--resume',(Resolve-Path -LiteralPath $Resume).Path) }
$settings=@{
    PYTHONPATH=(Join-Path $repo 'src')+[IO.Path]::PathSeparator+$repo
    CUBLAS_WORKSPACE_CONFIG=':4096:8'
    OMP_NUM_THREADS='6'
    MKL_NUM_THREADS='6'
    OPENBLAS_NUM_THREADS='6'
    PYTHONHASHSEED='0'
}
$old=@{}
$mutex=[System.Threading.Mutex]::new($false,'Local\TraceLightThresholdStudy')
$held=$false
Push-Location -LiteralPath $repo
try {
    try { $held=$mutex.WaitOne(0) } catch [System.Threading.AbandonedMutexException] { $held=$true }
    if (-not $held) { throw 'Another laboratory study is already active.' }
    foreach ($key in $settings.Keys) {
        $old[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key,$settings[$key],'Process')
    }
    & $exe @arguments --preflight
    if ($LASTEXITCODE -ne 0) { throw 'Data or environment preflight failed.' }
    if ($PreflightOnly) { return }
    & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_threshold_transfer.py tests/test_threshold_study.py tests/test_path_transfer.py
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic checks failed. Training was not started.' }
    if ($Edge -or $Union48) {
        & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_edge_transfer.py
        if ($LASTEXITCODE -ne 0) { throw 'Edge controls failed. Training was not started.' }
    }
    if ($Union48) {
        & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_union48.py
        if ($LASTEXITCODE -ne 0) { throw 'Union controls failed. Training was not started.' }
    }
    if ($MeanArchive) {
        & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_mean48.py
        if ($LASTEXITCODE -ne 0) { throw 'Class-mean checks failed. Training was not started.' }
    }
    if ($Trajectory) {
        & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_trajectory.py
        if ($LASTEXITCODE -ne 0) { throw 'Trajectory controls failed. Training was not started.' }
    }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Preserve the output and error log. Resume only with unchanged code and inputs.' }
} finally {
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key,$old[$key],'Process') }
    if ($held) { $mutex.ReleaseMutex() }
    $mutex.Dispose()
    Pop-Location
}

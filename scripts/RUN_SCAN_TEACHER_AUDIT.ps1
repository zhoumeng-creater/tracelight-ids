[CmdletBinding()]
param(
    [ValidateSet('preflight', 'history', 'prepare', 'run', 'pack')]
    [string]$Mode = 'preflight',
    [Parameter(Mandatory = $true)][string]$ProjectRoot,
    [string]$Python = 'python',
    [string]$ArchivePath,
    [string]$ForestPath,
    [string]$RawArchive,
    [string]$JavaDir,
    [string]$JavaExports,
    [string]$Output,
    [int]$RfJobs = 8,
    [int]$BatchSize = 1024,
    [ValidateSet('cuda', 'cpu')][string]$Device = 'cuda'
)

$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$project = (Resolve-Path -LiteralPath $ProjectRoot).Path
$exe = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$arguments = @('-B', '-X', 'utf8', '-m', 'workflows.scan_teacher_audit.run', $Mode,
               '--project-root', $project, '--rf-jobs', $RfJobs, '--batch-size', $BatchSize, '--device', $Device)
foreach ($pair in @{'--archive-path'=$ArchivePath; '--forest-path'=$ForestPath; '--raw-archive'=$RawArchive;
                     '--java-dir'=$JavaDir; '--java-exports'=$JavaExports; '--output'=$Output}.GetEnumerator()) {
    if ($pair.Value) {
        $arguments += @($pair.Key, $ExecutionContext.SessionState.Path.GetUnresolvedProviderPathFromPSPath($pair.Value))
    }
}
$previousPythonPath = $env:PYTHONPATH
Push-Location -LiteralPath $repo
try {
    $env:PYTHONPATH = (Join-Path $repo 'src') + [IO.Path]::PathSeparator + $repo
    & $exe @arguments
    $code = $LASTEXITCODE
} finally {
    $env:PYTHONPATH = $previousPythonPath
    Pop-Location
}
exit $code

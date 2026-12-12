[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [string]$Python = 'python',
    [string]$ArchivePath,
    [string]$ForestPath
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$project = (Resolve-Path -LiteralPath $ProjectRoot).Path
$exe = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$arguments = @('-B','-X','utf8','-m','workflows.context_transfer.run','--project-root',$project)
if ($ForestPath) { $arguments += @('--forest-path',(Resolve-Path -LiteralPath $ForestPath).Path) }
if ($ArchivePath) { $arguments += @('--archive-path',(Resolve-Path -LiteralPath $ArchivePath).Path) }
$old = $env:PYTHONPATH
Push-Location -LiteralPath $repo
try {
    $env:PYTHONPATH = (Join-Path $repo 'src') + [IO.Path]::PathSeparator + $repo
    & $exe -B -X utf8 -m pytest -q tests/test_context_transfer.py
    if ($LASTEXITCODE -ne 0) { throw 'Laboratory checks failed.' }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw 'See the failing phase above. Retain the lab output directory.' }
} finally {
    $env:PYTHONPATH = $old
    Pop-Location
}

[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [string]$Python = 'python',
    [string]$Run
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$project = (Resolve-Path -LiteralPath $ProjectRoot).Path
$exe = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$arguments = @('-B','-X','utf8','-m','workflows.context_transfer.residual','--project-root',$project)
if ($Run) { $arguments += @('--run',(Resolve-Path -LiteralPath $Run).Path) }
$old = $env:PYTHONPATH
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
Push-Location -LiteralPath $repo
try {
    $env:PYTHONPATH = (Join-Path $repo 'src') + [IO.Path]::PathSeparator + $repo
    $env:TEMP = (New-Item -ItemType Directory -Force -Path (Join-Path $repo 'local/context-residual-tmp')).FullName
    $env:TMP = $env:TEMP
    & $exe -B -X utf8 -m pytest -q tests/test_context_residual.py
    if ($LASTEXITCODE -ne 0) { throw 'Laboratory reader checks failed.' }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw 'See the failing phase above. Retain the lab output directory.' }
} finally {
    $env:PYTHONPATH = $old
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}

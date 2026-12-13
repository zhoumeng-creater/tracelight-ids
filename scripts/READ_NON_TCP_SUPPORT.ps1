[CmdletBinding()]
param(
    [Parameter(Mandatory=$true)][string]$ProjectRoot,
    [string]$Python = 'python',
    [string]$Run,
    [string]$Train
)
$ErrorActionPreference = 'Stop'
$repo = (Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$project = (Resolve-Path -LiteralPath $ProjectRoot).Path
$exe = (Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$arguments = @('-B','-X','utf8','-m','workflows.context_transfer.non_tcp','--project-root',$project)
if ($Run) { $arguments += @('--run',(Resolve-Path -LiteralPath $Run).Path) }
if ($Train) { $arguments += @("--train",(Resolve-Path -LiteralPath $Train).Path) }
$old = $env:PYTHONPATH
$oldTemp = $env:TEMP
$oldTmp = $env:TMP
Push-Location -LiteralPath $repo
try {
    $env:PYTHONPATH = (Join-Path $repo 'src') + [IO.Path]::PathSeparator + $repo
    $env:TEMP = (New-Item -ItemType Directory -Force -Path (Join-Path $repo 'local/non-tcp-support-tmp')).FullName
    $env:TMP = $env:TEMP
    & $exe -B -X utf8 -m pytest -q tests/test_context_residual.py tests/test_non_tcp_support.py
    if ($LASTEXITCODE -ne 0) { throw 'Laboratory reader checks failed.' }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw 'See the failing phase above. Retain the lab output directory.' }
} finally {
    $env:PYTHONPATH = $old
    $env:TEMP = $oldTemp
    $env:TMP = $oldTmp
    Pop-Location
}

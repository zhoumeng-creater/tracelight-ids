[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Python='python',
    [string]$Prepared,
    [string]$Archive
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$exe=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$options=@('--root',(Resolve-Path -LiteralPath $ProjectRoot).Path)
if ($Prepared) { $options+=@('--prepared',(Resolve-Path -LiteralPath $Prepared).Path) }
if ($Archive) { $options+=@('--archive',(Resolve-Path -LiteralPath $Archive).Path) }
$oldPath=$env:PYTHONPATH
Push-Location -LiteralPath $repo
try {
    $env:PYTHONPATH=(Join-Path $repo 'src')+[IO.Path]::PathSeparator+$repo
    & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_field_audit.py
    if ($LASTEXITCODE -ne 0) { throw 'Field audit tests failed' }
    & $exe -B -X utf8 -m workflows.field_audit @options
    if ($LASTEXITCODE -ne 0) { throw 'Field audit failed' }
} finally {
    $env:PYTHONPATH=$oldPath
    Pop-Location
}

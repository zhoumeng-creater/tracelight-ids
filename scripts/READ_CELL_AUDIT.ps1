[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Python='python',
    [string]$Archive,
    [string]$Prepared
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
$exe=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$arguments=@('-B','-X','utf8','-m','workflows.cell_audit','--root',(Resolve-Path -LiteralPath $ProjectRoot).Path)
if ($Archive) { $arguments+=@('--archive',(Resolve-Path -LiteralPath $Archive).Path) }
if ($Prepared) { $arguments+=@('--prepared',(Resolve-Path -LiteralPath $Prepared).Path) }
$previousPath=$env:PYTHONPATH
$previousDevices=$env:CUDA_VISIBLE_DEVICES
Push-Location -LiteralPath $repo
try {
    $env:PYTHONPATH=(Join-Path $repo 'src')+[IO.Path]::PathSeparator+$repo
    $env:CUDA_VISIBLE_DEVICES='-1'
    & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_cell_audit.py
    if ($LASTEXITCODE -ne 0) { throw 'Arithmetic or archive integrity check failed.' }
    & $exe @arguments
    if ($LASTEXITCODE -ne 0) { throw 'Keep the original artifacts and the complete error message.' }
} finally {
    $env:PYTHONPATH=$previousPath
    $env:CUDA_VISIBLE_DEVICES=$previousDevices
    Pop-Location
}

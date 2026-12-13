[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Archive,
    [string]$Python='python'
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
if (-not $Archive) {
    $root=Join-Path $ProjectRoot '实验归档'
    $matchesFound=@(Get-ChildItem -LiteralPath $root -File -Filter 'edge-transfer-results.zip' -Depth 1 |
        Where-Object { $_.Length -eq 27911281 -and (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash -eq '01d0bcc664ebcecaaffdece0a646f22140fc8c5c8e6ad85eb079fe4b853438d6' })
    if ($matchesFound.Count -ne 1) {
        $matchesFound | ForEach-Object { Write-Host $_.FullName }
        throw 'Specify -Archive with the full path to the original Edge35 ZIP.'
    }
    $Archive=$matchesFound[0].FullName
}
$source=(Resolve-Path -LiteralPath $Archive).Path
$exe=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
Push-Location -LiteralPath $repo
try {
    & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_joint_audit.py
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic checks failed.' }
    & $exe -B -X utf8 -m workflows.joint_audit $source
    if ($LASTEXITCODE -ne 0) { throw 'Audit failed.' }
} finally {
    Pop-Location
}

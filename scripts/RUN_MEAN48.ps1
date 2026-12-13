[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Python='python',
    [string]$Prepared,
    [string]$Archive,
    [string]$Resume,
    [switch]$PreflightOnly
)
$ErrorActionPreference='Stop'
$archiveRoot=Join-Path $ProjectRoot '实验归档'
if (-not $Resume -and -not $PreflightOnly) {
    $existing=@(Get-ChildItem -LiteralPath $archiveRoot -Filter 'mean48-*')
    if ($existing.Count -gt 0) {
        $existing | ForEach-Object { Write-Host $_.FullName }
        throw 'An earlier run exists. Check receipt.json and use -Resume for interrupted runs.'
    }
}
if (-not $Archive) {
    $root=Join-Path $ProjectRoot '实验归档'
    $found=@(Get-ChildItem -LiteralPath $root -File -Filter 'union48-results.zip' -Depth 1 |
        Where-Object { $_.Length -eq 21547164 -and (Get-FileHash -Algorithm SHA256 -LiteralPath $_.FullName).Hash -eq 'aab98abc30ac3592c02eec560c844e90585d97998afebf9b46d05bc4ce98b262' })
    if ($found.Count -ne 1) {
        $found | ForEach-Object { Write-Host $_.FullName }
        throw 'Specify -Archive with the full path to the original Union48 ZIP.'
    }
    $Archive=$found[0].FullName
}
$options=@{ProjectRoot=$ProjectRoot; Python=$Python; MeanArchive=$Archive; PreflightOnly=$PreflightOnly.IsPresent}
if ($Prepared) { $options.Prepared=$Prepared }
if ($Resume) { $options.Resume=$Resume }
& (Join-Path $PSScriptRoot 'RUN_THRESHOLD_TRANSFER.ps1') @options

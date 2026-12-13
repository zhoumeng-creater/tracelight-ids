[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Python='python',
    [string]$Prepared,
    [string]$Resume,
    [switch]$PreflightOnly
)
$ErrorActionPreference='Stop'
$archive=Join-Path $ProjectRoot '实验归档'
if (-not $Resume -and -not $PreflightOnly) {
    $existing=@(Get-ChildItem -LiteralPath $archive -Filter 'union48-*')
    if ($existing.Count -gt 0) {
        $existing | ForEach-Object { Write-Host $_.FullName }
        throw 'An earlier run exists. Check receipt.json and use -Resume for interrupted runs.'
    }
}
$options=@{ProjectRoot=$ProjectRoot; Python=$Python; Union48=$true; PreflightOnly=$PreflightOnly.IsPresent}
if ($Prepared) { $options.Prepared=$Prepared }
if ($Resume) { $options.Resume=$Resume }
& (Join-Path $PSScriptRoot 'RUN_THRESHOLD_TRANSFER.ps1') @options

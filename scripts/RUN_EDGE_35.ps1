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
    $existing=@(Get-ChildItem -LiteralPath $archive -Filter 'edge-transfer-*')
    if ($existing.Count -gt 0) {
        $existing | ForEach-Object { Write-Host $_.FullName }
        Write-Host 'Existing edge-transfer run found. No new study started. Check receipt.json before resuming.'
        return
    }
}
$options=@{ProjectRoot=$ProjectRoot; Python=$Python; Edge=$true; PreflightOnly=$PreflightOnly.IsPresent}
if ($Prepared) { $options.Prepared=$Prepared }
if ($Resume) { $options.Resume=$Resume }
Write-Host 'Five fields, 35 cuts, four inner folds, 25 outer models.'
& (Join-Path $PSScriptRoot 'RUN_THRESHOLD_TRANSFER.ps1') @options

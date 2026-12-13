[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Python='python',
    [string]$Prepared,
    [string]$Resume,
    [switch]$PreflightOnly
)
$options=@{ProjectRoot=$ProjectRoot; Python=$Python; Trajectory=$true; PreflightOnly=$PreflightOnly.IsPresent}
if ($Prepared) { $options.Prepared=$Prepared }
if ($Resume) { $options.Resume=$Resume }
& (Join-Path $PSScriptRoot 'RUN_THRESHOLD_TRANSFER.ps1') @options

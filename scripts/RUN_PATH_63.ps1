[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Python='python',
    [string]$Prepared,
    [switch]$PreflightOnly
)
$ErrorActionPreference='Stop'
$project=(Resolve-Path -LiteralPath $ProjectRoot).Path
$archive=(Resolve-Path -LiteralPath (Join-Path $project '实验归档')).Path
$revision='f3fe8ffe1128df6e101552aa9e5d06cb312c0b6c'
$results='path-transfer-results.zip'

function Show-PathTransferArtifacts {
    $items=@(Get-ChildItem -LiteralPath $archive -Filter 'path-transfer-*' -Force)
    if ($items.Count -eq 0) { return $false }
    foreach ($item in $items) {
        Write-Host $item.FullName
        if (-not $item.PSIsContainer) { continue }
        $receipt=Join-Path $item.FullName 'receipt.json'
        if (Test-Path -LiteralPath $receipt -PathType Leaf) {
            $record=Get-Content -LiteralPath $receipt -Raw -Encoding UTF8 | ConvertFrom-Json
            Write-Host "运行记录 complete=$($record.complete)"
        }
        foreach ($name in @($results, "$results.sha256.json")) {
            $file=Join-Path $item.FullName $name
            if (Test-Path -LiteralPath $file -PathType Leaf) { Write-Host $file }
        }
    }
    return $true
}

Write-Host 'UNSW 条件配对迁移，63 个模型。旧版 69 组结果保留。'
if (Show-PathTransferArtifacts) {
    Write-Host '发现本轮文件或运行目录，本次未启动。请先核对完成状态和两个回传文件。'
    return
}
$repo=git rev-parse --show-toplevel
if ($LASTEXITCODE -ne 0) { throw '请在实验室 tracelight-ids 仓库根目录运行。' }
$tree=Join-Path $repo '.worktrees/path-transfer-20261213'
if (-not (Test-Path -LiteralPath $tree)) {
    git -C $repo fetch origin refs/heads/research/threshold-transfer-20261213
    if ($LASTEXITCODE -ne 0) { throw '无法获取实验分支。' }
    git -C $repo worktree add --detach $tree $revision
    if ($LASTEXITCODE -ne 0) { throw '无法创建工作树，未启动。' }
}
$head=git -C $tree rev-parse HEAD
if ($LASTEXITCODE -ne 0 -or $head -ne $revision) { throw "现有目录版本不符，未修改，预期 $revision" }
$entry=Join-Path $tree 'scripts/RUN_THRESHOLD_TRANSFER.ps1'
if (-not (Test-Path -LiteralPath (Join-Path $tree '.git'))) { throw '工作树标识缺失。' }
$changes=git -C $tree status --porcelain --untracked-files=no
if ($LASTEXITCODE -ne 0 -or $changes) { throw '工作树有改动或无法读取，未启动。' }
$options=@{ProjectRoot=$project; Python=$Python; Paths=$true; PreflightOnly=$PreflightOnly.IsPresent}
if ($Prepared) { $options.Prepared=$Prepared }
Write-Host "path-transfer $head"
& $entry @options
if (-not $PreflightOnly) {
    if (-not (Show-PathTransferArtifacts)) { throw '未找到回传目录，请保留控制台输出。' }
}

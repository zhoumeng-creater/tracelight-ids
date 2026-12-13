[CmdletBinding()]
param(
    [string]$ProjectRoot='D:\zhoumeng\Graduate\毕业论文',
    [string]$Archive,
    [string]$Prepared,
    [string]$Python='python'
)
$ErrorActionPreference='Stop'
$repo=(Resolve-Path -LiteralPath (Join-Path $PSScriptRoot '..')).Path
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
if (-not $Prepared) {
    $folders=@(
        (Join-Path $ProjectRoot '代码\tracelight-ids\data\prepared-v1'),
        (Join-Path (Split-Path -Parent $ProjectRoot) 'data\prepared-v1'),
        (Join-Path $ProjectRoot 'data\prepared-v1')
    )
    foreach ($dir in $folders) {
        $file=Join-Path $dir 'train.parquet'
        if ((Test-Path -LiteralPath $file -PathType Leaf) -and (Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -eq '0812b8867aac98ad143f8651cd96d6edddaa22c5e2f36cf6c6077a2b9083fd6a') {
            $Prepared=$dir
            break
        }
    }
    if (-not $Prepared) { throw 'Specify -Prepared with the original prepared-v1 folder.' }
}
$source=(Resolve-Path -LiteralPath $Archive).Path
$folder=(Resolve-Path -LiteralPath $Prepared).Path
$exe=(Get-Command $Python -CommandType Application -ErrorAction Stop | Select-Object -First 1).Source
$settings=@{
    PYTHONPATH=(Join-Path $repo 'src')+[IO.Path]::PathSeparator+$repo
    OMP_NUM_THREADS='6'
    MKL_NUM_THREADS='6'
    OPENBLAS_NUM_THREADS='6'
    PYTHONHASHSEED='0'
}
$old=@{}
Push-Location -LiteralPath $repo
try {
    foreach ($key in $settings.Keys) {
        $old[$key]=[Environment]::GetEnvironmentVariable($key,'Process')
        [Environment]::SetEnvironmentVariable($key,$settings[$key],'Process')
    }
    & $exe -B -X utf8 -m pytest -q -p no:cacheprovider tests/test_selection_audit.py
    if ($LASTEXITCODE -ne 0) { throw 'Synthetic checks failed.' }
    & $exe -B -X utf8 -m workflows.selection_audit $source $folder
    if ($LASTEXITCODE -ne 0) { throw 'Selection audit failed. Preserve the complete error.' }
} finally {
    foreach ($key in $old.Keys) { [Environment]::SetEnvironmentVariable($key,$old[$key],'Process') }
    Pop-Location
}

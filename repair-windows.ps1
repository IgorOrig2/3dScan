# Repair an existing Windows installation without deleting the existing venv or user files.
param([string]$Ref = 'main')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$dest = Join-Path $env:LOCALAPPDATA 'SenseForge'
$tmp = Join-Path $env:TEMP ('SenseForge-repair-' + [guid]::NewGuid().ToString('N'))
try {
    if (-not (Test-Path (Join-Path $dest 'package.json'))) { throw 'SenseForge installation not found.' }
    if (-not (Get-Command node.exe -ErrorAction SilentlyContinue) -or -not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw 'Node.js is not available in PATH. Restart Windows or install Node.js LTS.' }
    foreach ($port in @(5173,8765)) {
        if (Get-NetTCPConnection -State Listen -LocalPort $port -ErrorAction SilentlyContinue) { throw "Port $port is in use. Close all SenseForge windows and retry." }
    }
    $python = Join-Path $dest '.venv39\Scripts\python.exe'
    if (-not (Test-Path $python)) {
        & py.exe -3.9 -m venv (Join-Path $dest '.venv39')
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.9 x64 is required.' }
    }
    & $python -c 'import sys; assert sys.version_info[:2] == (3, 9) and sys.maxsize > 2**32'
    if ($LASTEXITCODE -ne 0) { throw 'The .venv39 environment must use 64-bit Python 3.9. Rename it, then run repair again.' }
    & $python -m pip install 'numpy<2' 'pyrealsense2==2.50.0.3812'
    if ($LASTEXITCODE -ne 0) { throw 'Python dependencies could not be installed.' }
    New-Item -ItemType Directory -Force $tmp | Out-Null
    $zip = Join-Path $tmp 'source.zip'
    Invoke-WebRequest -UseBasicParsing -Uri ('https://github.com/IgorOrig2/3dScan/archive/refs/heads/' + $Ref + '.zip') -OutFile $zip
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $tmp 'source')
    $source = @(Get-ChildItem (Join-Path $tmp 'source') -Directory)
    if ($source.Count -ne 1 -or -not (Test-Path (Join-Path $source[0].FullName 'src\main.ts'))) { throw 'Invalid source archive.' }
    # Only managed application files are overwritten; venvs, projects and other user files remain intact.
    foreach ($item in @('daemon','public','src','index.html','package.json','package-lock.json','tsconfig.json','vite.config.ts','vitest.config.ts','start-windows.cmd','desktop','install-desktop.cmd','install-desktop.ps1')) {
        Copy-Item -Path (Join-Path $source[0].FullName $item) -Destination $dest -Recurse -Force
    }
    Push-Location $dest
    try {
        & npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw 'npm ci failed.' }
        # The desktop shell serves dist/, not the Vite source tree.
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Could not build the updated application.' }
    } finally { Pop-Location }
    Write-Host 'Repair complete. Starting SenseForge.' -ForegroundColor Green
    & (Join-Path $dest 'start-windows.cmd')
} catch {
    Write-Host "Repair failed: $($_.Exception.Message)" -ForegroundColor Red
    exit 1
} finally {
    if (Test-Path $tmp) { Remove-Item -LiteralPath $tmp -Recurse -Force -ErrorAction SilentlyContinue }
}

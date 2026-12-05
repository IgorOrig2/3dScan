# Install the optional desktop shell into an existing SenseForge installation.
$ErrorActionPreference = 'Stop'
try {
    $root = $PSScriptRoot
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) { throw 'Нужна 64-битная Windows 10/11.' }
    if (-not (Test-Path (Join-Path $root 'daemon\senseforge_daemon.py'))) { throw 'Сначала установите SenseForge.' }
    if (-not (Test-Path (Join-Path $root '.venv39\Scripts\python.exe')) -and -not (Test-Path (Join-Path $root '.venv\Scripts\python.exe'))) { throw 'Не найдено Python-окружение SenseForge. Сначала восстановите программу.' }
    if (-not (Get-Command npm.cmd -ErrorAction SilentlyContinue)) { throw 'Не найден Node.js. Переустановите или восстановите SenseForge.' }
    Write-Host 'Установка Windows-приложения (Electron)...' -ForegroundColor Cyan
    & npm.cmd ci --include=dev --prefix (Join-Path $root 'desktop')
    if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить пакеты Electron. Проверьте доступ к npm и повторите.' }
    & node.exe (Join-Path $root 'desktop\node_modules\electron\install.js')
    if ($LASTEXITCODE -ne 0) { throw 'Не удалось скачать Electron. Проверьте доступ к GitHub и повторите.' }
    Push-Location $root
    try {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось собрать интерфейс.' }
    } finally { Pop-Location }
    $exe = Join-Path $root 'desktop\node_modules\electron\dist\electron.exe'
    if (-not (Test-Path $exe)) { throw 'Не найден electron.exe после установки.' }
    $shell = New-Object -ComObject WScript.Shell
    $desktopPath = [Environment]::GetFolderPath('Desktop')
    $link = $shell.CreateShortcut((Join-Path $desktopPath 'SenseForge Desktop.lnk'))
    $link.TargetPath = $exe
    $link.Arguments = '"' + (Join-Path $root 'desktop') + '"'
    $link.WorkingDirectory = $root
    $link.Description = 'SenseForge: приложение для Windows'
    $link.Save()
    Write-Host 'Готово. Запускайте ярлык SenseForge Desktop на рабочем столе.' -ForegroundColor Green
    Start-Process -FilePath $exe -ArgumentList ('"' + (Join-Path $root 'desktop') + '"') -WorkingDirectory $root
} catch {
    Write-Host ("Ошибка установки Windows-приложения: " + $_.Exception.Message) -ForegroundColor Red
    exit 1
}

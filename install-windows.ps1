# SenseForge installer for Windows 10/11. Run from a regular PowerShell process.
param([string]$Ref = 'main')
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
$destination = Join-Path $env:LOCALAPPDATA 'SenseForge'
$temp = Join-Path $env:TEMP ('SenseForge-install-' + [guid]::NewGuid().ToString('N'))
function Step($text) { Write-Host "`n== $text ==" -ForegroundColor Cyan }
function Refresh-Path {
    $env:Path = [Environment]::GetEnvironmentVariable('Path','Machine') + ';' + [Environment]::GetEnvironmentVariable('Path','User')
    $env:Path += ';' + (Join-Path $env:LOCALAPPDATA 'Programs\Python\Launcher')
}
function Require-Command($name, $id) {
    if (Get-Command $name -ErrorAction SilentlyContinue) { return }
    if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw "Не найден $name и winget. Установите $id вручную и повторите запуск." }
    Step "Установка $id через winget (возможен запрос подтверждения)"
    & winget install --id $id --exact --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity
    if ($LASTEXITCODE -ne 0) { throw "winget не установил $id (код $LASTEXITCODE). Установите его вручную и повторите." }
    Refresh-Path
    if (-not (Get-Command $name -ErrorAction SilentlyContinue)) { throw "$name установлен, но не найден. Закройте CMD, откройте заново и повторите." }
}
try {
    if ($env:OS -ne 'Windows_NT' -or -not [Environment]::Is64BitOperatingSystem) { throw 'Нужна 64-битная Windows 10/11.' }
    if (Test-Path $destination) { throw "Каталог $destination уже существует. Для безопасности он не перезаписывается. Переименуйте его и повторите." }
    Step 'Проверка программ'
    Refresh-Path
    Require-Command 'node.exe' 'OpenJS.NodeJS.LTS'
    $nodeVersion = [version]((& node.exe -p 'process.versions.node'))
    if ($nodeVersion -lt [version]'22.12.0') { throw 'Нужен Node.js 22.12 или новее. Обновите Node.js LTS и повторите.' }
    Require-Command 'py.exe' 'Python.Python.3.9'
    & py.exe -3.9 -c 'import sys; assert sys.version_info[:2] == (3,9)'
    if ($LASTEXITCODE -ne 0) {
        if (-not (Get-Command winget -ErrorAction SilentlyContinue)) { throw 'Установите Python 3.9 x64 и повторите.' }
        & winget install --id Python.Python.3.9 --exact --source winget --accept-package-agreements --accept-source-agreements --disable-interactivity
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить Python 3.9.' }
        Refresh-Path
        & py.exe -3.9 -c 'import sys; assert sys.version_info[:2] == (3,9)'
        if ($LASTEXITCODE -ne 0) { throw 'Python 3.9 не найден. Откройте CMD заново и повторите.' }
    }
    Step 'Скачивание SenseForge'
    New-Item -ItemType Directory -Path $temp -Force | Out-Null
    $zip = Join-Path $temp 'source.zip'
    $uri = 'https://github.com/IgorOrig2/3dScan/archive/refs/heads/' + $Ref + '.zip'
    Invoke-WebRequest -UseBasicParsing -Uri $uri -OutFile $zip
    Expand-Archive -LiteralPath $zip -DestinationPath (Join-Path $temp 'source')
    $source = @(Get-ChildItem (Join-Path $temp 'source') -Directory)
    if ($source.Count -ne 1 -or -not (Test-Path (Join-Path $source[0].FullName 'package-lock.json'))) { throw 'Некорректный архив проекта.' }
    Move-Item -LiteralPath $source[0].FullName -Destination $destination
    Step 'Установка зависимостей интерфейса'
    Push-Location $destination
    try {
        & npm.cmd ci
        if ($LASTEXITCODE -ne 0) { throw 'npm ci завершился с ошибкой.' }
        Step 'Установка Python и драйвера захвата'
        & py.exe -3.9 -m venv .venv
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось создать виртуальное окружение.' }
        & .\.venv\Scripts\python.exe -m pip install "numpy<2" "pyrealsense2==2.50.0.3812"
        if ($LASTEXITCODE -ne 0) { throw 'Не удалось установить numpy/pyrealsense2 для SR300. Проверьте сеть и совместимость Python.' }
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Сборка завершилась с ошибкой.' }
    } finally { Pop-Location }
    Step 'Создание ярлыка'
    $shell = New-Object -ComObject WScript.Shell
    $desktop = [Environment]::GetFolderPath('Desktop')
    $shortcut = $shell.CreateShortcut((Join-Path $desktop 'SenseForge.lnk'))
    $shortcut.TargetPath = Join-Path $destination 'start-windows.cmd'
    $shortcut.WorkingDirectory = $destination
    $shortcut.Description = 'Запустить SenseForge'
    $shortcut.Save()
    Write-Host "Установка завершена. Запускайте SenseForge с рабочего стола." -ForegroundColor Green
    Write-Host 'Совместимость конкретного Sense 2 с pyrealsense2 необходимо проверить отдельно.'
    & (Join-Path $destination 'start-windows.cmd')
} catch {
    Write-Host "`nОшибка: $($_.Exception.Message)" -ForegroundColor Red
    if (Test-Path $destination) { Write-Host "Частичная установка осталась в $destination. Переименуйте или удалите её перед повтором." }
    exit 1
} finally {
    if (Test-Path $temp) { Remove-Item -LiteralPath $temp -Recurse -Force -ErrorAction SilentlyContinue }
}

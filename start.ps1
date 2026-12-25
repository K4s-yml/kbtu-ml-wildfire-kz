# Demo launcher: venv, dependencies, first user, API, interface.
# -Demo: synthetic model and data (the screen says so), for showing the interface without the team files.
param([switch]$Demo)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
if ($Demo) { $env:MODEL_PATH = "data\demo\wildfire_bundle.joblib"; $env:DATA_PATH = "data\demo\dataset.parquet"; $env:LIVE_CACHE = "data\demo\live"; $env:DEMO = "1" }
else { $env:DEMO = "" }
$model = if ($env:MODEL_PATH) { $env:MODEL_PATH } else { "models\wildfire_bundle.joblib" }
$data = if ($env:DATA_PATH) { $env:DATA_PATH } else { "data\dataset.parquet" }
if (-not $Demo) { foreach ($f in $model, $data) { if (-not (Test-Path $f)) { Write-Host "Нет файла $f (см. api\README.md). Интерфейс без них: demo.bat" -ForegroundColor Red; exit 1 } } }

# a second copy would silently connect to the first one API, which may be serving demo data
if (Get-NetTCPConnection -LocalPort 8000 -State Listen -ErrorAction SilentlyContinue) {
    Write-Host "Порт 8000 занят: приложение уже открыто в другом окне. Закройте его и запустите снова." -ForegroundColor Red; exit 1
}

$py = ".venv\Scripts\python.exe"
if (-not (Test-Path $py)) { py -3.12 -m venv .venv; if (-not (Test-Path $py)) { python -m venv .venv } }
if (-not (Test-Path ".venv\ready")) {
    # trust the Windows certificate store (needed behind antivirus / proxy HTTPS inspection)
    & $py -c "import ssl; c=ssl.create_default_context(); open('.venv/ca.pem','w').write(''.join(ssl.DER_cert_to_PEM_cert(d) for d in c.get_ca_certs(True)))"
    & $py -m pip install --timeout 120 --retries 8 --cert .venv\ca.pem -r api\requirements.txt -r frontend\requirements.txt
    if ($LASTEXITCODE -ne 0) { exit 1 }
    New-Item -ItemType File ".venv\ready" | Out-Null
}
if ($Demo -and -not (Test-Path $data)) { & $py -m api.demo; if ($LASTEXITCODE -ne 0) { exit 1 } }
$users = if ($env:USERS_FILE) { $env:USERS_FILE } else { "api\users.json" }
if (-not (Test-Path $users)) {
    # a mistyped password must not start the app with no user at all
    foreach ($attempt in 1..3) {
        Write-Host "Придумайте пароль (от 8 символов) для пользователя admin. При вводе он не виден."
        & $py -m api.auth add admin --name "Администратор" --role "Администратор"
        if (Test-Path $users) { break }
    }
    if (-not (Test-Path $users)) { Write-Host "Пользователь не создан, запустите ещё раз." -ForegroundColor Red; exit 1 }
}

$api = Start-Process $py "-m uvicorn api.server:app --host 127.0.0.1 --port 8000" -PassThru -NoNewWindow
try {
    Write-Host "Считаю прогноз на все дни, подождите..."
    while ($true) {
        if ($api.HasExited) { Write-Host "API не запустился, смотрите ошибку выше" -ForegroundColor Red; exit 1 }
        try { Invoke-RestMethod http://127.0.0.1:8000/api/v1/health -TimeoutSec 2 | Out-Null; break } catch { Start-Sleep 2 }
    }
    $env:API_URL = "http://127.0.0.1:8000"
    Set-Location frontend
    Write-Host "Откройте в браузере http://127.0.0.1:8501 (F11 - на весь экран). Не закрывайте это окно." -ForegroundColor Green
    & "..\$py" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --browser.gatherUsageStats false
} finally { Stop-Process -Id $api.Id -Force -ErrorAction SilentlyContinue }

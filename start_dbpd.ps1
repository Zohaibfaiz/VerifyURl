# Launch DBPD Backend (FastAPI on :8000) and Frontend (React on :5173)
$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path

Write-Host "Starting DBPD Backend on http://127.0.0.1:8000 ..." -ForegroundColor Cyan
$backend = Start-Process -FilePath "$Root\.venv\Scripts\python.exe" `
    -ArgumentList "-m", "uvicorn", "app.main:app", "--host", "127.0.0.1", "--port", "8000" `
    -WorkingDirectory "$Root\backend" -PassThru

Write-Host "Starting DBPD Frontend on http://localhost:5173 ..." -ForegroundColor Green
$frontend = Start-Process -FilePath "node" `
    -ArgumentList "dev-server.mjs" `
    -WorkingDirectory "$Root\frontend" -PassThru

Write-Host ""
Write-Host "DBPD is running!" -ForegroundColor Yellow
Write-Host "  Dashboard UI : http://localhost:5173  (or http://127.0.0.1:8000)"
Write-Host "  Swagger Docs : http://127.0.0.1:8000/docs"
Write-Host "Press Ctrl+C to stop both servers."

try {
    Wait-Process -Id $backend.Id, $frontend.Id
} finally {
    Stop-Process -Id $backend.Id, $frontend.Id -ErrorAction SilentlyContinue
}

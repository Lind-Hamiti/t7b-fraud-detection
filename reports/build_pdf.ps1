# Rebuilds reports\progress_report.pdf from progress_report.html with headless Microsoft Edge.
# Usage (from the repository root):  powershell -ExecutionPolicy Bypass -File reports\build_pdf.ps1
$ErrorActionPreference = "Stop"
$edge = "C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"
$html = Join-Path $PSScriptRoot "progress_report.html"
$pdf = Join-Path $PSScriptRoot "progress_report.pdf"
$url = "file:///" + ($html -replace "\\", "/")
Start-Process -FilePath $edge -Wait -NoNewWindow -ArgumentList @(
    "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
    "--user-data-dir=$env:TEMP\edge-pdf", "--print-to-pdf=$pdf", $url)
$text = [Text.Encoding]::ASCII.GetString([IO.File]::ReadAllBytes($pdf))
$pages = ([regex]::Matches($text, "/Type\s*/Page[^s]")).Count
Write-Host "$pdf : $pages page(s) (limit: 2)"

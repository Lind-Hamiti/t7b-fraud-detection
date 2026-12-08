# Downloads the public fraud data sets used by T7-B into data/raw (not committed to git).
#   PaySim (Kaggle ealaxi/paysim1, CC BY-SA 4.0)              ~186 MB zip / 494 MB CSV
#   ULB credit card fraud (Kaggle mlg-ulb/creditcardfraud, ODbL) ~69 MB zip / 151 MB CSV
# Usage (from the repository root):  powershell -ExecutionPolicy Bypass -File scripts\download_data.ps1
$ErrorActionPreference = "Stop"
$root = Split-Path -Parent $PSScriptRoot
$sets = @(
    @{ name = "paysim"; slug = "ealaxi/paysim1"; file = "PS_20174392719_1491204439457_log.csv" },
    @{ name = "ulb"; slug = "mlg-ulb/creditcardfraud"; file = "creditcard.csv" }
)
foreach ($s in $sets) {
    $dir = Join-Path $root "data\raw\$($s.name)"
    New-Item -ItemType Directory -Force $dir | Out-Null
    $csv = Join-Path $dir $s.file
    if (Test-Path $csv) { Write-Host "$($s.name): already present"; continue }
    $zip = Join-Path $dir "$($s.name).zip"
    Write-Host "$($s.name): downloading $($s.slug) ..."
    curl.exe -L --fail -o $zip "https://www.kaggle.com/api/v1/datasets/download/$($s.slug)"
    Expand-Archive -Path $zip -DestinationPath $dir -Force
    Write-Host "$($s.name): $((Get-Item $csv).Length) bytes"
}

$ErrorActionPreference = "Stop"
Set-Location (Join-Path $PSScriptRoot "..")
$py = "python"
$ok = $true
try { & $py -c "import numpy, scipy, torch" 2>$null } catch { $ok = $false }
if (-not $ok) {
  if (-not (Test-Path ".venv\Scripts\python.exe")) { & $py -m venv .venv }
  $py = ".venv\Scripts\python.exe"
  & $py -m pip install --quiet --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-demo.txt
}
& $py scripts/verify_manifests.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
& $py scripts/run_quick_demo.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

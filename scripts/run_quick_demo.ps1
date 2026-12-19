$ErrorActionPreference = "Stop"
python scripts/verify_manifests.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
python scripts/run_quick_demo.py
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

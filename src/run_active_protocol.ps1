param()

$codeRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$preflight = Join-Path $codeRoot "check_after_label_relock_inputs.py"
$protocol = Join-Path $codeRoot "experiments\protocol_revision_after_clinical_labels\run_after_label_relock.py"

Push-Location $codeRoot
try {
    python $preflight
    if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }

    python $protocol
    exit $LASTEXITCODE
}
finally {
    Pop-Location
}

# Regenera el proyecto de punta a punta: EDA → entrenamiento (--cv) → evaluación → figuras.
# Uso: powershell -ExecutionPolicy Bypass -File scripts\run_all.ps1
$ErrorActionPreference = 'Stop'

$root = Split-Path -Parent $PSScriptRoot
$python = Join-Path $root '.venv\Scripts\python.exe'
if (-not (Test-Path $python)) {
    throw "No existe el entorno virtual del proyecto: $python"
}
Set-Location $root

$steps = @(
    @{ name = '01_eda.py';              args = @('scripts\01_eda.py') },
    @{ name = '02_train.py --cv';       args = @('scripts\02_train.py', '--cv') },
    @{ name = '03_evaluate.py';         args = @('scripts\03_evaluate.py') },
    @{ name = '04_figures.py';          args = @('scripts\04_figures.py') }
)

$started = Get-Date
foreach ($step in $steps) {
    $script = Join-Path $root $step.args[0]
    if (-not (Test-Path $script)) {
        Write-Warning "Se omite $($step.name): no existe $script"
        continue
    }
    Write-Host "==> $($step.name)"
    $stepStarted = Get-Date
    & $python @($step.args)
    if ($LASTEXITCODE -ne 0) {
        throw "Fallo $($step.name) (codigo de salida $LASTEXITCODE)"
    }
    Write-Host ("    {0} en {1:N1} s" -f $step.name, ((Get-Date) - $stepStarted).TotalSeconds)
}

Write-Host ("Listo en {0:N1} min" -f ((Get-Date) - $started).TotalMinutes)

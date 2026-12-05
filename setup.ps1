<#
  One-command setup for Windows:   .\setup.ps1          (CPU)
                                   .\setup.ps1 -Cuda    (NVIDIA GPU, CUDA 12.4 wheels)
  Creates a Python 3.11 virtual environment with the exact versions in requirements.lock.
  Needs: any Python (to bootstrap uv) or uv already installed. uv downloads Python 3.11 itself.
  Set SITETUNE_VENV to put the environment somewhere else (useful when the project path is long).
#>
param([switch]$Cuda)
$ErrorActionPreference = "Stop"
$root = $PSScriptRoot
$venv = if ($env:SITETUNE_VENV) { $env:SITETUNE_VENV } else { Join-Path $root ".venv" }
$env:UV_NATIVE_TLS = "1"   # use the operating system's certificate store (works behind TLS-inspecting proxies)

function Invoke-Uv {
    if (Get-Command uv -ErrorAction SilentlyContinue) { & uv @args } else { & python -m uv @args }
    if ($LASTEXITCODE -ne 0) { throw "uv $($args -join ' ') failed" }
}

if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Write-Host "Installing uv (MIT/Apache-2.0) with pip..."
    & python -m pip install --user --quiet "uv==0.9.5"
    if ($LASTEXITCODE -ne 0) { throw "could not install uv; install it from https://docs.astral.sh/uv/ and re-run" }
}

Invoke-Uv python install 3.11
Invoke-Uv venv --python 3.11 --allow-existing $venv
$py = Join-Path $venv "Scripts\python.exe"
Invoke-Uv pip install --python $py -r (Join-Path $root "requirements.lock") --index-strategy unsafe-best-match
if ($Cuda) {
    Invoke-Uv pip install --python $py --reinstall "torch==2.6.0+cu124" "torchvision==0.21.0+cu124" `
        --index-url https://download.pytorch.org/whl/cu124
}
Invoke-Uv pip install --python $py --no-deps -e $root

& $py -m sitetune.cli --help | Select-Object -First 1
Write-Host ""
Write-Host "Done. Activate with:  $venv\Scripts\Activate.ps1"
Write-Host "Then run the demo:    sitetune demo"

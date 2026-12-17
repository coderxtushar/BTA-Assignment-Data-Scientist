# MedScript-Eval Windows setup (PowerShell 5.1+). Run from the repository root:
#   powershell -ExecutionPolicy Bypass -File scripts\setup_windows.ps1 [-Cpu]
param([switch]$Cpu)

$ErrorActionPreference = "Stop"
$py = (Get-Command python -ErrorAction Stop).Source
Write-Host "Python: $(& $py --version)"
$free = [math]::Round((Get-PSDrive (Get-Location).Drive.Name).Free / 1GB, 1)
Write-Host "Free disk on this drive: $free GB (need ~4 GB for venv + TrOCR-small checkpoint)"

if (-not (Test-Path .venv)) { & $py -m venv .venv }
$vpy = ".venv\Scripts\python.exe"
& $vpy -m pip install --upgrade pip

$hasGpu = $false
try { nvidia-smi | Out-Null; $hasGpu = $true } catch {}
if ($Cpu -or -not $hasGpu) {
    Write-Host "Installing CPU PyTorch"
    & $vpy -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cpu
} else {
    Write-Host "NVIDIA GPU detected - installing CUDA 12.4 PyTorch"
    & $vpy -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu124
}
& $vpy -m pip install -r requirements.txt
& $vpy -c "import torch; print('torch', torch.__version__, 'cuda', torch.cuda.is_available())"
Write-Host "Done. Activate with: .venv\Scripts\Activate.ps1"

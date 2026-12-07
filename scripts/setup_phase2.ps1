param()
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $py = ".\.venv\Scripts\python.exe"
    if (-not (Test-Path -LiteralPath $py)) {throw "Phase 1 project environment is missing."}
    uv pip install --python $py -r requirements-phase2.txt -c requirements.txt --index-strategy unsafe-best-match
    if ($LASTEXITCODE) {throw "Phase 2 package installation failed."}
    & $py -c "import torch,cadquery,vtk; assert torch.cuda.is_available() and 'sm_120' in torch.cuda.get_arch_list(); print(torch.cuda.get_device_name())"
    if ($LASTEXITCODE) {throw "CUDA or CAD verification failed."}
    & $py -c "from pathlib import Path; import torch; p=Path('ml/pretrained/efficientnet_b0_rwightman-7f5810bc.pth'); p.parent.mkdir(parents=True,exist_ok=True); torch.hub.download_url_to_file('https://download.pytorch.org/models/'+p.name,str(p),hash_prefix='7f5810bc') if not p.exists() else None"
    if ($LASTEXITCODE) {throw "Pretrained weight acquisition failed."}
} finally {Pop-Location}

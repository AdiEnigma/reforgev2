param(
    [ValidateSet("pilot","sprint","extended")] [string]$Tier = "pilot",
    [int]$Workers = 2,
    [switch]$Resume,
    [switch]$ABC,
    [switch]$SetupOnly
)
$ErrorActionPreference = "Stop"
Push-Location (Join-Path $PSScriptRoot "..")
try {
    $python = Join-Path (Get-Location) ".venv\Scripts\python.exe"
    $uv = Get-Command uv -ErrorAction SilentlyContinue
    if (-not (Test-Path -LiteralPath $python)) {
        if ($uv) { & uv venv --python 3.11 .venv }
        else { & py -3.11 -m venv .venv }
        if ($LASTEXITCODE) { throw "Could not create the project Python 3.11 environment." }
    }
    & $python -c "import sys,pathlib; assert sys.version_info[:2]==(3,11) and pathlib.Path(sys.prefix).resolve()==pathlib.Path('.venv').resolve()"
    if ($LASTEXITCODE) { throw "The existing project environment is incompatible with the Python 3.11 lock." }
    if ($uv) { & uv pip sync --python $python requirements.txt }
    else { & $python -m pip install -r requirements.txt }
    if ($LASTEXITCODE) { throw "Dependency installation failed." }
    if (-not $SetupOnly) {
        $opts = @("--tier",$Tier,"--workers",$Workers)
        if ($Resume) { $opts += "--resume" }
        if ($ABC) { $opts += "--abc" }
        & $python scripts/prepare_dataset.py @opts
        if ($LASTEXITCODE) { throw "Dataset preparation failed." }
    }
} finally { Pop-Location }


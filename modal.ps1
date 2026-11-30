param(
    [Parameter(ValueFromRemainingArguments = $true)]
    [string[]]$ModalArgs
)

# Keep Modal credentials, Python caches and temporary files in this project.
$ErrorActionPreference = 'Stop'
$modalRoot = $PSScriptRoot
$modalPython = Join-Path $modalRoot '.venv-modal\Scripts\python.exe'
$modalState = Join-Path $modalRoot '.local-modal'
if (-not (Test-Path -LiteralPath $modalPython)) {
    throw 'The project-local Modal environment is missing.'
}
$modalEnvironment = @{
    MODAL_CONFIG_PATH = (Join-Path $modalState 'modal.toml')
    TEMP = (Join-Path $modalState 'tmp')
    TMP = (Join-Path $modalState 'tmp')
    PIP_CACHE_DIR = (Join-Path $modalState 'cache\pip')
    PIP_CONFIG_FILE = 'NUL'
    PYTHONUSERBASE = (Join-Path $modalState 'python-user')
    PYTHONDONTWRITEBYTECODE = '1'
    PYTHONNOUSERSITE = '1'
    PYTHONUTF8 = '1'
    PYTHONIOENCODING = 'utf-8'
}
$modalPrevious = @{}
try {
    foreach ($key in $modalEnvironment.Keys) {
        $modalPrevious[$key] = [Environment]::GetEnvironmentVariable($key, 'Process')
        [Environment]::SetEnvironmentVariable($key, $modalEnvironment[$key], 'Process')
    }
    foreach ($folder in @('tmp', 'cache\pip', 'python-user')) {
        New-Item -ItemType Directory -Force -Path (Join-Path $modalState $folder) | Out-Null
    }
    Push-Location -LiteralPath $modalRoot
    try {
        & $modalPython -m modal @ModalArgs
        $modalExitCode = $LASTEXITCODE
    } finally {
        Pop-Location
    }
} finally {
    foreach ($key in $modalPrevious.Keys) {
        [Environment]::SetEnvironmentVariable($key, $modalPrevious[$key], 'Process')
    }
}
exit $modalExitCode

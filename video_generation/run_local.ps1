param(
    [string]$PythonPath = "python",
    [int]$Port = 8003,
    [string]$Device = "",
    [string]$ModelCache = ".\models_cache\namaa_dahih_lora_hf",
    [string]$OutputDir = ".\outputs",
    [string]$EnvFile = ".\.env"
)

$ErrorActionPreference = "Stop"

$env:PYTHONIOENCODING = "utf-8"

if (Test-Path $EnvFile) {
    Get-Content $EnvFile | ForEach-Object {
        $line = $_.Trim()
        if (-not $line -or $line.StartsWith("#") -or -not $line.Contains("=")) {
            return
        }
        $key, $value = $line.Split("=", 2)
        [Environment]::SetEnvironmentVariable($key.Trim(), $value.Trim(), "Process")
    }
}

$env:VIDEO_OUTPUT_DIR = $OutputDir
$env:VIDEO_MODEL_CACHE = $ModelCache
$env:VIDEO_REFERENCE_WAV = ".\reference.wav"
$env:VIDEO_AUDIO_BACKEND_DIR = ".\audio_backend"

if ($Device) {
    $env:VIDEO_DEVICE = $Device
}

New-Item -ItemType Directory -Force $env:VIDEO_OUTPUT_DIR | Out-Null
New-Item -ItemType Directory -Force $env:VIDEO_MODEL_CACHE | Out-Null

& $PythonPath -m uvicorn app:app --host 0.0.0.0 --port $Port

<#
.SYNOPSIS
  Zero-clone Windows launcher for DreamWiki cross-OS interactive TUI installer (PowerShell 5.1 / 7+).
.EXAMPLE
  # Zero-clone interactive TUI:
  $env:DREAMWIKI_HUB_URL = "http://127.0.0.1:8788"; irm "$env:DREAMWIKI_HUB_URL/client/install.ps1" | iex
.EXAMPLE
  # Local checkout interactive TUI:
  .\client\install.ps1
.EXAMPLE
  # Non-interactive selective install:
  .\client\install.ps1 -HubUrl "http://127.0.0.1:8788" -Harnesses "claude,codex"
#>
param(
    [string]$HubUrl = "",
    [string]$FallbackUrl = "",
    [double]$MinScore = 0.62,
    [string]$Harnesses = "",
    [string]$Token = "",
    [string]$Device = "",
    [switch]$NonInteractive,
    [switch]$Interactive,
    [switch]$DryRun,
    [switch]$PrintMcp
)

$ErrorActionPreference = "Stop"

# Resolve script directory safely (empty when executed via `irm ... | iex`)
$ScriptDir = ""
if ($MyInvocation.MyCommand -and $MyInvocation.MyCommand.Path) {
    $ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
}

if (-not $HubUrl -and $env:DREAMWIKI_HUB_URL) {
    $HubUrl = $env:DREAMWIKI_HUB_URL.Trim()
}

# Locate a real Python 3.8+ interpreter (skipping the Windows Store stub)
function Find-DreamWikiPython {
    $candidates = @(
        @("py", "-3"),
        @("python"),
        @("python3")
    )
    foreach ($cand in $candidates) {
        $exe = $cand[0]
        $prefix = @()
        if ($cand.Count -gt 1) { $prefix = $cand[1..($cand.Count - 1)] }
        $cmd = Get-Command $exe -ErrorAction SilentlyContinue
        if (-not $cmd) { continue }
        try {
            & $exe @prefix -c "import sys; raise SystemExit(0 if sys.version_info >= (3, 8) else 1)" 2>$null | Out-Null
            if ($LASTEXITCODE -eq 0) {
                return @{ Exe = $exe; Prefix = $prefix }
            }
        } catch {
            continue
        }
    }
    return $null
}

$pyInfo = Find-DreamWikiPython
if (-not $pyInfo) {
    Write-Error "Python 3.8+ is required to run DreamWiki setup. Install Python 3 from https://www.python.org/downloads/ and retry."
    exit 1
}

$localSetup = if ($ScriptDir) { Join-Path $ScriptDir "setup.py" } else { "" }
$tmpSetup = ""
$setupPath = ""
$pyArgs = @()
$pyArgs += $pyInfo.Prefix

try {
    if ($localSetup -and (Test-Path -LiteralPath $localSetup -PathType Leaf)) {
        $setupPath = $localSetup
        $pyArgs += $setupPath
        $pyArgs += @("--client-dir", $ScriptDir)
    } else {
        if (-not $HubUrl) {
            if ($NonInteractive) {
                Write-Error "HubUrl is required for zero-clone non-interactive install (pass -HubUrl or set DREAMWIKI_HUB_URL)."
                exit 1
            }
            $entered = Read-Host "DreamWiki Hub URL [http://127.0.0.1:8788]"
            $HubUrl = if ($entered -and $entered.Trim()) { $entered.Trim() } else { "http://127.0.0.1:8788" }
        }
        $cleanHub = $HubUrl.TrimEnd("/")
        $tmpSetup = Join-Path ([System.IO.Path]::GetTempPath()) ("dreamwiki-setup-" + $PID + ".py")
        $downloadUrl = "$cleanHub/client/setup.py"
        Invoke-WebRequest -Uri $downloadUrl -OutFile $tmpSetup -UseBasicParsing -TimeoutSec 15
        $setupPath = $tmpSetup
        $pyArgs += $setupPath
    }

    if ($HubUrl) { $pyArgs += @("--hub-url", $HubUrl.Trim()) }
    if ($FallbackUrl) { $pyArgs += @("--fallback-url", $FallbackUrl.Trim()) }
    if ($PSBoundParameters.ContainsKey("MinScore")) { $pyArgs += @("--min-score", "$MinScore") }
    if ($Harnesses) { $pyArgs += @("--harnesses", $Harnesses.Trim()) }
    if ($Token) { $pyArgs += @("--token", $Token.Trim()) }
    if ($Device) { $pyArgs += @("--device", $Device.Trim()) }
    if ($NonInteractive) { $pyArgs += "--non-interactive" }
    if ($Interactive) { $pyArgs += "--interactive" }
    if ($DryRun) { $pyArgs += "--dry-run" }
    if ($PrintMcp) { $pyArgs += "--print-mcp" }

    & $pyInfo.Exe @pyArgs
    exit $LASTEXITCODE
}
finally {
    if ($tmpSetup -and (Test-Path -LiteralPath $tmpSetup)) {
        Remove-Item -LiteralPath $tmpSetup -Force -ErrorAction SilentlyContinue
    }
}

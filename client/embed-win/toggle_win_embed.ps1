<#
.SYNOPSIS
    One-click start / stop / status / toggle helper for DreamWiki Windows Qwen3-Embedding service.
.DESCRIPTION
    Lets you instantly release GPU VRAM before launching heavy 3A games or ComfyUI workflows;
    NAS DreamWiki automatically fails over to its identical CPU Qwen3-Embedding container within 300ms.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File client\embed-win\toggle_win_embed.ps1 -Action toggle
#>

[CmdletBinding()]
param(
    [ValidateSet("status", "stop", "start", "toggle")]
    [string]$Action = "toggle",
    [string]$TaskName = "DreamWiki-Qwen3-Embed",
    [string]$InstallDir = "D:\tools\qwen3-embed",
    [int]$Port = 8790
)

$ErrorActionPreference = "Stop"

function Test-EmbedHealthy {
    param([int]$ListenPort)
    try {
        $resp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$ListenPort/health" -TimeoutSec 2
        return ($resp.StatusCode -eq 200)
    } catch {
        return $false
    }
}

function Get-EmbedProcesses {
    param([int]$ListenPort)
    $found = @()
    $procs = Get-CimInstance Win32_Process -Filter "Name = 'llama-server.exe'" -ErrorAction SilentlyContinue
    foreach ($p in $procs) {
        if ($p.CommandLine -and ($p.CommandLine -match "--port\s+$ListenPort\b") -and ($p.CommandLine -match "--embeddings")) {
            $found += $p
        }
    }
    return $found
}

function Toggle-EmbedService {
    param(
        [string]$Mode,
        [string]$Name,
        [int]$ListenPort
    )

    $running = @(Get-EmbedProcesses -ListenPort $ListenPort)
    $healthy = Test-EmbedHealthy -ListenPort $ListenPort

    if ($Mode -eq "status") {
        if ($healthy) {
            Write-Host "[RUNNING] DreamWiki Qwen3-Embedding is healthy on 127.0.0.1:$ListenPort (PID: $(($running | ForEach-Object { $_.ProcessId }) -join ', '))"
            return
        }
        Write-Host "[STOPPED] DreamWiki Qwen3-Embedding is offline on port $ListenPort (NAS CPU fallback active)."
        return
    }

    if ($Mode -eq "toggle") {
        if ($healthy -or $running.Count -gt 0) {
            $Mode = "stop"
        } else {
            $Mode = "start"
        }
    }

    if ($Mode -eq "stop") {
        $task = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
        if ($task) {
            Stop-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
        }
        foreach ($p in $running) {
            Stop-Process -Id $p.ProcessId -Force -ErrorAction SilentlyContinue
        }
        Write-Host "[STOPPED] Windows Qwen3-Embedding paused (VRAM freed; NAS CPU fallback takes over seamlessly)."
        return
    }

    if ($Mode -eq "start") {
        $task = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
        $vbsPath = Join-Path $InstallDir "launch-hidden.vbs"
        if ($task) {
            Start-ScheduledTask -TaskName $Name
        } elseif (Test-Path $vbsPath) {
            Start-Process -FilePath "wscript.exe" -ArgumentList "//B //NoLogo `"$vbsPath`"" -WorkingDirectory $InstallDir -WindowStyle Hidden
        } else {
            throw "Neither Scheduled Task '$Name' nor launcher '$vbsPath' found. Run install_win_embed.ps1 first."
        }
        for ($i = 0; $i -lt 20; $i++) {
            Start-Sleep -Milliseconds 500
            if (Test-EmbedHealthy -ListenPort $ListenPort) {
                Write-Host "[STARTED] Windows Qwen3-Embedding is back online at http://127.0.0.1:$ListenPort/health"
                return
            }
        }
        throw "Started Windows Qwen3-Embedding, but http://127.0.0.1:$ListenPort/health did not become ready within 10s."
    }
}

Toggle-EmbedService -Mode $Action -Name $TaskName -ListenPort $Port

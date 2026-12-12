<#
.SYNOPSIS
    Install DreamWiki Windows native CUDA Qwen3-Embedding llama-server as a zero-window auto-starting Scheduled Task.
.DESCRIPTION
    Creates a zero-flash hidden launcher for llama-server.exe (--embeddings --pooling last),
    registers an auto-starting Windows Scheduled Task at user logon with restart-on-failure,
    and optionally restricts Windows Firewall inbound access to private LAN and Tailscale subnets only.
.EXAMPLE
    powershell -ExecutionPolicy Bypass -File client\embed-win\install_win_embed.ps1 -InstallDir D:\tools\qwen3-embed -StartNow
#>

[CmdletBinding()]
param(
    [string]$InstallDir = "D:\tools\qwen3-embed",
    [string]$ServerExe = "",
    [string]$ModelPath = "",
    [int]$Port = 8790,
    [int]$CtxSize = 4096,
    [int]$BatchSize = 2048,
    [int]$GpuLayers = 99,
    [string]$TaskName = "DreamWiki-Qwen3-Embed",
    [string[]]$AllowedSubnets = @("192.168.1.0/24", "100.64.0.0/10"),
    [switch]$SkipFirewall,
    [switch]$StartNow
)

$ErrorActionPreference = "Stop"

if (-not $ServerExe) {
    $ServerExe = Join-Path $InstallDir "llama-server.exe"
}
if (-not $ModelPath) {
    $ModelPath = Join-Path $InstallDir "Qwen3-Embedding-0.6B-Q8_0.gguf"
}

function Register-EmbedTask {
    param(
        [string]$Name,
        [string]$WorkDir,
        [string]$ExePath,
        [string]$GgufPath,
        [int]$ListenPort,
        [int]$Ctx,
        [int]$Batch,
        [int]$Ngl
    )

    if (-not (Test-Path $ExePath)) {
        throw "llama-server.exe not found at '$ExePath'. Download a CUDA release of llama.cpp and place it there first."
    }
    if (-not (Test-Path $GgufPath)) {
        throw "GGUF model not found at '$GgufPath'. Place the exact same Qwen3-Embedding-0.6B-Q8_0.gguf file used on NAS here."
    }

    $logDir = Join-Path $WorkDir "logs"
    New-Item -ItemType Directory -Force -Path $logDir | Out-Null

    $argsList = "--model `"$GgufPath`" --host 0.0.0.0 --port $ListenPort --embeddings --pooling last -c $Ctx -b $Batch -ub $Batch -ngl $Ngl"
    $cmdLine = "`"$ExePath`" $argsList"

    # Zero-window VBScript wrapper prevents any console flash at Windows logon
    $vbsPath = Join-Path $WorkDir "launch-hidden.vbs"
    $escapedCmd = $cmdLine.Replace('"', '""')
    $vbsBody = @(
        "Set shell = CreateObject(""WScript.Shell"")",
        "shell.CurrentDirectory = ""$WorkDir""",
        "shell.Run ""$escapedCmd"", 0, False"
    ) -join "`r`n"
    Set-Content -Path $vbsPath -Value $vbsBody -Encoding ASCII

    $registeredMode = "scheduled_task"
    try {
        $action = New-ScheduledTaskAction -Execute "wscript.exe" -Argument "//B //NoLogo `"$vbsPath`"" -WorkingDirectory $WorkDir
        $userId = if ($env:USERDOMAIN) { "$($env:USERDOMAIN)\$($env:USERNAME)" } else { $env:USERNAME }
        $trigger = New-ScheduledTaskTrigger -AtLogOn -User $userId
        $settings = New-ScheduledTaskSettingsSet `
            -Hidden `
            -AllowStartIfOnBatteries `
            -DontStopIfGoingOnBatteries `
            -StartWhenAvailable `
            -ExecutionTimeLimit (New-TimeSpan -Days 0) `
            -RestartCount 3 `
            -RestartInterval (New-TimeSpan -Minutes 1)

        $existing = Get-ScheduledTask -TaskName $Name -ErrorAction SilentlyContinue
        if ($existing) {
            Unregister-ScheduledTask -TaskName $Name -Confirm:$false
        }

        Register-ScheduledTask `
            -TaskName $Name `
            -Action $action `
            -Trigger $trigger `
            -Settings $settings `
            -Description "DreamWiki v4.0 native CUDA Qwen3-Embedding-0.6B server (hidden background task)" | Out-Null
    } catch {
        # Fallback for non-elevated user shells: per-user HKCU Run key launches the exact same zero-window VBS wrapper
        $registeredMode = "hkcu_run"
        $runKey = "HKCU:\Software\Microsoft\Windows\CurrentVersion\Run"
        $runVal = "wscript.exe //B //NoLogo `"$vbsPath`""
        Set-ItemProperty -Path $runKey -Name $Name -Value $runVal
    }

    Write-Host "[OK] Registered hidden auto-start ($registeredMode) '$Name'"
    Write-Host "     Launcher : $vbsPath"
    Write-Host "     Endpoint : http://127.0.0.1:$ListenPort/v1/embeddings"
    return @{ Mode = $registeredMode; VbsPath = $vbsPath }
}

function Ensure-LanFirewallRule {
    param(
        [int]$ListenPort,
        [string[]]$Subnets
    )

    $ruleName = "DreamWiki-Qwen3-Embed-LAN-Tailscale"
    $isAdmin = ([Security.Principal.WindowsPrincipal] [Security.Principal.WindowsIdentity]::GetCurrent()).IsInRole(
        [Security.Principal.WindowsBuiltInRole]::Administrator
    )
    if (-not $isAdmin) {
        Write-Warning "Skipping Windows Firewall rule '$ruleName' because current shell is not Administrator."
        Write-Warning "Re-run elevated or add an inbound TCP/$ListenPort rule restricted to: $($Subnets -join ', ')"
        return
    }

    $existingRule = Get-NetFirewallRule -DisplayName $ruleName -ErrorAction SilentlyContinue
    if ($existingRule) {
        Remove-NetFirewallRule -DisplayName $ruleName | Out-Null
    }
    New-NetFirewallRule `
        -DisplayName $ruleName `
        -Direction Inbound `
        -Action Allow `
        -Protocol TCP `
        -LocalPort $ListenPort `
        -RemoteAddress $Subnets `
        -Profile Private,Domain | Out-Null
    Write-Host "[OK] Configured Firewall rule '$ruleName' (TCP/$ListenPort -> $($Subnets -join ', '))"
}

$regInfo = Register-EmbedTask `
    -Name $TaskName `
    -WorkDir $InstallDir `
    -ExePath $ServerExe `
    -GgufPath $ModelPath `
    -ListenPort $Port `
    -Ctx $CtxSize `
    -Batch $BatchSize `
    -Ngl $GpuLayers

if (-not $SkipFirewall) {
    Ensure-LanFirewallRule -ListenPort $Port -Subnets $AllowedSubnets
}

if ($StartNow) {
    if ($regInfo.Mode -eq "scheduled_task") {
        Start-ScheduledTask -TaskName $TaskName
    } else {
        Start-Process -FilePath "wscript.exe" -ArgumentList "//B //NoLogo `"$($regInfo.VbsPath)`"" -WorkingDirectory $InstallDir -WindowStyle Hidden
    }
    $ok = $false
    for ($i = 0; $i -lt 20; $i++) {
        Start-Sleep -Milliseconds 500
        try {
            $resp = Invoke-WebRequest -UseBasicParsing -Uri "http://127.0.0.1:$Port/health" -TimeoutSec 2
            if ($resp.StatusCode -eq 200) {
                $ok = $true
                break
            }
        } catch {
            # Waiting for model warmup
        }
    }
    if ($ok) {
        Write-Host "[OK] Qwen3-Embedding server is healthy at http://127.0.0.1:$Port/health"
    } else {
        Write-Warning "Scheduled Task started, but /health did not respond within 10s. Check '$InstallDir' or GPU driver."
    }
}

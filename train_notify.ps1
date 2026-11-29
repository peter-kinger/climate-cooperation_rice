param(
    [Parameter(Mandatory = $true)]
    [string]$RunDir,
    [string]$Config = "configs/gpu.yaml",
    [int]$Iterations = 0,
    [switch]$NoDesktop
)

# 用法：powershell -ExecutionPolicy Bypass -File .\train_notify.ps1 -Config configs/gpu.yaml -RunDir runs/new_run
# Iterations 不传时使用 YAML 设置；NoDesktop 只保留终端提示。
$ErrorActionPreference = "Stop"

function Show-TrainingNotification {
    param([string]$Title, [string]$Message, [bool]$Succeeded)

    # 使用系统托盘气泡，不打开需要点击确认的对话框。
    Add-Type -AssemblyName System.Windows.Forms
    Add-Type -AssemblyName System.Drawing
    $notice = New-Object System.Windows.Forms.NotifyIcon
    $notice.Icon = [System.Drawing.SystemIcons]::Information
    $notice.Visible = $true
    try {
        if ($Succeeded) {
            [System.Media.SystemSounds]::Asterisk.Play()
            $icon = [System.Windows.Forms.ToolTipIcon]::Info
        } else {
            [System.Media.SystemSounds]::Hand.Play()
            $icon = [System.Windows.Forms.ToolTipIcon]::Error
        }
        $notice.ShowBalloonTip(8000, $Title, $Message, $icon)
        # 暂时保留通知对象，让系统有时间显示气泡。
        Start-Sleep -Seconds 8
    } finally {
        $notice.Dispose()
    }
}

Push-Location -LiteralPath $PSScriptRoot
$timer = [System.Diagnostics.Stopwatch]::StartNew()
$trainingExitCode = 1
try {
    $trainArgs = @("run", "python", "-m", "rllib_cpu.train", "--config", $Config, "--output", $RunDir)
    if ($Iterations -gt 0) {
        $trainArgs += @("--iterations", "$Iterations")
    }

    Write-Host "Starting training: $RunDir"
    & uv @trainArgs
    # 以训练进程退出码判断成功，避免把中途异常也提示成训练完成。
    $trainingExitCode = $LASTEXITCODE
} catch {
    Write-Host $_.Exception.Message -ForegroundColor Red
} finally {
    $timer.Stop()
    $duration = $timer.Elapsed.ToString("hh\:mm\:ss")
    $succeeded = ($trainingExitCode -eq 0)
    if ($succeeded) {
        $title = "RICE training completed"
        Write-Host "[SUCCESS] $RunDir | Time: $duration | Model: $RunDir/checkpoint" -ForegroundColor Green
    } else {
        $title = "RICE training failed"
        Write-Host "[FAILED] $RunDir | Time: $duration | Exit code: $trainingExitCode. Check the error above." -ForegroundColor Red
    }

    if (-not $NoDesktop) {
        try {
            Show-TrainingNotification -Title $title -Message "$RunDir`nTime: $duration" -Succeeded $succeeded
        } catch {
            # Windows 通知被禁用时，不改变训练本身的结果。
            Write-Warning "Desktop notification unavailable: $($_.Exception.Message)"
        }
    }
    Pop-Location
}
exit $trainingExitCode

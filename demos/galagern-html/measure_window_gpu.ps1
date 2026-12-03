param(
    [Parameter(Mandatory = $true)][string]$Executable,
    [Parameter(Mandatory = $true)][string]$Output
)
$ErrorActionPreference = 'Stop'
Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class GalagernGpuProbe {
    [StructLayout(LayoutKind.Sequential)] public struct Rect { public int Left, Top, Right, Bottom; }
    [DllImport("user32.dll")] public static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] public static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] static extern bool BringWindowToTop(IntPtr window);
    [DllImport("user32.dll")] static extern uint GetWindowThreadProcessId(IntPtr window, IntPtr process);
    [DllImport("user32.dll")] static extern bool AttachThreadInput(uint caller, uint target, bool attach);
    [DllImport("kernel32.dll")] static extern uint GetCurrentThreadId();
    [DllImport("user32.dll")] static extern bool GetClientRect(IntPtr window, out Rect rect);
    [DllImport("user32.dll")] static extern bool PostMessage(IntPtr window, uint message, UIntPtr wparam, IntPtr lparam);
    [DllImport("user32.dll")] static extern bool SetProcessDpiAwarenessContext(IntPtr context);
    public static Rect Client(IntPtr window) {
        SetProcessDpiAwarenessContext(new IntPtr(-4));
        Rect rect;
        if (!GetClientRect(window, out rect)) throw new InvalidOperationException("The probe window closed");
        return rect;
    }
    public static bool Click(IntPtr window, Rect rect, int x, int y) {
        return PostMessage(window, 0x0202, UIntPtr.Zero,
            new IntPtr((y * rect.Bottom / 820 << 16) | (x * rect.Right / 1200)));
    }
    public static bool Focus(IntPtr window) {
        uint caller = GetCurrentThreadId();
        uint active = GetWindowThreadProcessId(GetForegroundWindow(), IntPtr.Zero);
        bool attached = active != 0 && active != caller && AttachThreadInput(caller, active, true);
        try {
            BringWindowToTop(window);
            SetForegroundWindow(window);
        } finally {
            if (attached) AttachThreadInput(caller, active, false);
        }
        return GetForegroundWindow() == window;
    }
}
'@

function Read-Engines($filter) {
    $values = @{}
    foreach ($counter in Get-CimInstance Win32_PerfRawData_GPUPerformanceCounters_GPUEngine -Filter $filter) {
        $values[$counter.Name] = $counter
    }
    return $values
}

function Compare-Engines($before, $after) {
    $usage = @{}
    foreach ($name in $before.Keys) {
        $start = $before[$name]
        $end = $after[$name]
        if ($null -eq $end -or $end.RunningTime -lt $start.RunningTime -or
            $end.Timestamp_Sys100NS -le $start.Timestamp_Sys100NS) { continue }
        $engine = $name -replace '^pid_\d+_', ''
        $elapsed = [double]($end.Timestamp_Sys100NS - $start.Timestamp_Sys100NS)
        $usage[$engine] += 100 * [double]($end.RunningTime - $start.RunningTime) / $elapsed
    }
    $usage.GetEnumerator() | ForEach-Object {
        [pscustomobject]@{ Engine = $_.Key; Percent = [Math]::Round($_.Value, 4) }
    } | Sort-Object Percent -Descending
}

$destination = New-Item -ItemType Directory -Force -Path $Output
$logs = $destination.FullName
$exe = (Get-Item -LiteralPath $Executable).FullName
$previous = [GalagernGpuProbe]::GetForegroundWindow()
$stdout = Join-Path $logs 'gpu-test-stdout.txt'
$stderr = Join-Path $logs 'gpu-test-stderr.txt'
$probe = Start-Process -FilePath $exe -ArgumentList @('galagern','--browser-window','--expedition') -WindowStyle Hidden -RedirectStandardOutput $stdout -RedirectStandardError $stderr -PassThru
try {
    $deadline = (Get-Date).AddSeconds(10)
    do {
        $probe.Refresh()
        if ($probe.HasExited) { throw (Get-Content -LiteralPath $stderr -Raw) }
        $ready = Select-String -Quiet -SimpleMatch 'browser_window_ready ' -LiteralPath $stdout
        if ($ready -and $probe.MainWindowHandle -ne 0) { break }
        Start-Sleep -Milliseconds 100
    } while ((Get-Date) -lt $deadline)
    if (-not $ready -or $probe.MainWindowHandle -eq 0) { throw 'The probe window did not start' }
    $hwnd = $probe.MainWindowHandle
    [void](New-Object -ComObject WScript.Shell).AppActivate([int]$probe.Id)
    if (-not [GalagernGpuProbe]::Focus($hwnd)) { throw 'The test window could not be activated' }
    $rect = [GalagernGpuProbe]::Client($hwnd)
    $worker = Get-CimInstance Win32_Process -Filter "ParentProcessId = $($probe.Id) AND Name = 'yae-browser-worker.exe'"
    if ($null -eq $worker) { throw 'Renderer process not found' }
    $filter = "Name LIKE 'pid_$($probe.Id)_%' OR Name LIKE 'pid_$($worker.ProcessId)_%'"
    if (-not [GalagernGpuProbe]::Click($hwnd, $rect, 650, 452)) { throw 'Cannot select the trench' }
    Start-Sleep -Milliseconds 300
    $idleStart = Read-Engines $filter
    Start-Sleep -Milliseconds 1700
    $idleEnd = Read-Engines $filter
    $idle = @(Compare-Engines $idleStart $idleEnd)
    $motionStart = Read-Engines $filter
    $segments = [System.Collections.Generic.List[double]]::new()
    $previousSample = $motionStart
    $stopwatch = [Diagnostics.Stopwatch]::StartNew()
    0..5 | ForEach-Object {
        $x = if ($_ % 2 -eq 0) { 230 } else { 493 }
        if ([GalagernGpuProbe]::GetForegroundWindow() -ne $hwnd) {
            throw 'The test window lost focus'
        }
        if (-not [GalagernGpuProbe]::Click($hwnd, $rect, $x, 504)) { throw 'Cannot advance the expedition' }
        Start-Sleep -Milliseconds 1510
        $motionEnd = Read-Engines $filter
        $busy = @(Compare-Engines $previousSample $motionEnd)
        if ($busy.Count -eq 0) { throw 'No GPU engines appeared in the interval' }
        $segments.Add($busy[0].Percent)
        $previousSample = $motionEnd
    }
    $elapsed = $stopwatch.Elapsed.TotalSeconds
    $motion = @(Compare-Engines $motionStart $motionEnd)
    if ($idle.Count -eq 0 -or $motion.Count -eq 0 -or $motion[0].Percent -le 0) {
        throw 'GPU counters did not measure the intended workload'
    }
    $report = [ordered]@{
        viewport = @($rect.Right, $rect.Bottom)
        vsync = 1
        windows_counters = 'GPU Engine RunningTime by window and CUDA worker'
        idle_seconds_target = 1.7
        trips = 6
        motion_seconds = [Math]::Round($elapsed, 3)
        idle_busiest_engine_percent = $idle[0].Percent
        motion_busiest_engine_percent = $motion[0].Percent
        motion_segments_busiest_engine_percent = @($segments.ToArray())
        idle = @($idle | Where-Object Percent -GT 0)
        motion = @($motion | Where-Object Percent -GT 0)
    }
    $json = $report | ConvertTo-Json -Depth 5
    $json | Set-Content -LiteralPath (Join-Path $logs 'gpu-usage.json') -Encoding utf8
    $json
} finally {
    if (-not $probe.HasExited) {
        $restore = [GalagernGpuProbe]::GetForegroundWindow() -eq $probe.MainWindowHandle
        [void]$probe.CloseMainWindow()
        if ($restore -and $previous -ne [IntPtr]::Zero) {
            [void][GalagernGpuProbe]::SetForegroundWindow($previous)
        }
    }
}

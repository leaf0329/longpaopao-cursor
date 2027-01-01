# Run with the overlay visible. Click a text field, then leave the mouse
# and keyboard alone for 15 seconds. No messages are sent to the app:
# even a WM_NULL probe can reset Windows' hung-window detection (#3).
$ErrorActionPreference = 'Stop'
if (-not ('IdleOverlayProbe' -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.Runtime.InteropServices;
public static class IdleOverlayProbe {
    [DllImport("user32.dll", CharSet = CharSet.Unicode)]
    public static extern IntPtr FindWindow(string windowClass, string title);
    [DllImport("user32.dll")] public static extern bool IsWindowVisible(IntPtr hwnd);
    [DllImport("user32.dll")] public static extern bool IsHungAppWindow(IntPtr hwnd);
    [DllImport("user32.dll")] static extern bool GetLastInputInfo(ref LastInput info);
    [StructLayout(LayoutKind.Sequential)]
    struct LastInput { public uint size, tick; }
    public static uint LastInputTick() {
        var info = new LastInput { size = (uint)Marshal.SizeOf(typeof(LastInput)) };
        if (!GetLastInputInfo(ref info)) throw new InvalidOperationException("GetLastInputInfo failed");
        return info.tick;
    }
}
'@
}

$overlay = [IdleOverlayProbe]::FindWindow('ShuBeanOverlayClass', 'ShuBeanOverlay')
if ($overlay -eq [IntPtr]::Zero) { throw 'Start ShuBeanCursorDesktop.exe first.' }
Write-Host 'Keep the overlay visible and stop input for 15 seconds.'
$timeout = [Diagnostics.Stopwatch]::StartNew()
$idle = [Diagnostics.Stopwatch]::StartNew()
$lastInput = [IdleOverlayProbe]::LastInputTick()
while ($idle.Elapsed.TotalSeconds -lt 15) {
    Start-Sleep -Milliseconds 100
    if (-not [IdleOverlayProbe]::IsWindowVisible($overlay)) { throw 'Overlay disappeared.' }
    if ([IdleOverlayProbe]::IsHungAppWindow($overlay)) { throw 'Windows marked the overlay as hung.' }
    $tick = [IdleOverlayProbe]::LastInputTick()
    if ($tick -ne $lastInput) {
        $lastInput = $tick
        $idle.Restart()
    }
    if ($timeout.Elapsed.TotalSeconds -ge 90) { throw 'No uninterrupted 15-second idle interval.' }
}
Write-Host 'PASS: overlay stayed visible without a hung-window flag for 15 idle seconds.'

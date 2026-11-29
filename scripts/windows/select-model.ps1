# Open a local Windows file picker. Inputs are data, never executable text.
param(
    [Parameter(Mandatory)][ValidateSet('ninfer', 'llamacpp', 'polystrata', 'radiance')][string]$Backend,
    [string]$InitialDirectory = '',
    [switch]$Folder,
    [switch]$Template,
    [switch]$Projector
)
$ErrorActionPreference = 'Stop'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Windows.Forms
[Windows.Forms.Application]::EnableVisualStyles()

Add-Type -TypeDefinition @'
using System;
using System.Diagnostics;
using System.Runtime.InteropServices;

public sealed class KVMemPickerWindow : IDisposable
{
    private const uint ObjectShow = 0x8002;
    private const uint Owner = 4;
    private const uint NoSize = 0x0001, NoMove = 0x0002, NoActivate = 0x0010, NoOwnerZOrder = 0x0200;
    private static readonly IntPtr Topmost = new IntPtr(-1);
    private readonly IntPtr owner;
    private readonly IntPtr previousForeground;
    private readonly WinEventProc onShow;
    private readonly IntPtr hook;

    public KVMemPickerWindow(IntPtr owner)
    {
        this.owner = owner;
        previousForeground = GetForegroundWindow();
        onShow = BringPickerForward;
        using (Process process = Process.GetCurrentProcess())
        {
            // Out-of-context callbacks run on this STA's modal message loop.
            hook = SetWinEventHook(ObjectShow, ObjectShow, IntPtr.Zero, onShow,
                (uint)process.Id, 0, 0);
        }
    }

    private void BringPickerForward(IntPtr hookHandle, uint eventType, IntPtr window,
        int objectId, int childId, uint threadId, uint eventTime)
    {
        if (window == IntPtr.Zero || objectId != 0 || childId != 0 || GetWindow(window, Owner) != owner)
            return;

        // The invisible owner is separate from the shell's actual picker window.
        SetWindowPos(window, Topmost, 0, 0, 0, 0, NoSize | NoMove | NoActivate | NoOwnerZOrder);
        // Respect a focus change to another app while the dialog was opening.
        if (GetForegroundWindow() == previousForeground)
            SetForegroundWindow(window);
    }

    public void Dispose()
    {
        if (hook != IntPtr.Zero)
            UnhookWinEvent(hook);
        GC.KeepAlive(onShow);
    }

    private delegate void WinEventProc(IntPtr hookHandle, uint eventType, IntPtr window,
        int objectId, int childId, uint threadId, uint eventTime);
    [DllImport("user32.dll")] private static extern IntPtr SetWinEventHook(uint eventMin, uint eventMax,
        IntPtr module, WinEventProc callback, uint process, uint thread, uint flags);
    [DllImport("user32.dll")] private static extern bool UnhookWinEvent(IntPtr hookHandle);
    [DllImport("user32.dll")] private static extern IntPtr GetWindow(IntPtr window, uint command);
    [DllImport("user32.dll")] private static extern IntPtr GetForegroundWindow();
    [DllImport("user32.dll")] private static extern bool SetForegroundWindow(IntPtr window);
    [DllImport("user32.dll")] private static extern bool SetWindowPos(IntPtr window, IntPtr after,
        int x, int y, int width, int height, uint flags);
}
'@

$dialog = if ($Folder) { New-Object Windows.Forms.FolderBrowserDialog } else { New-Object Windows.Forms.OpenFileDialog }
$owner = New-Object Windows.Forms.Form
$placement = $null
try {
    $owner.TopMost = $true
    $owner.ShowInTaskbar = $false
    if ($Folder) {
        $dialog.Description = 'KVMem - Select model folder to scan'
        $dialog.ShowNewFolderButton = $false
        if ($InitialDirectory -and (Test-Path -LiteralPath $InitialDirectory -PathType Container)) {
            $dialog.SelectedPath = $InitialDirectory
        }
    } else {
        $dialog.Title = if ($Template) { 'KVMem - Select chat template' } elseif ($Projector) { 'KVMem - Select vision projector' } else { 'KVMem - Select model' }
        $dialog.Filter = if ($Template) { 'Chat template (*.jinja;*.j2;*.txt)|*.jinja;*.j2;*.txt|All files (*.*)|*.*' } elseif ($Projector) { 'Vision projector (*.gguf)|*.gguf' } elseif ($Backend -eq 'radiance') { 'Radiance model (*.rad)|*.rad' } elseif ($Backend -eq 'ninfer') { 'NInfer model (*.ninfer)|*.ninfer' } else { 'GGUF model (*.gguf)|*.gguf' }
        $dialog.CheckFileExists = $true
        $dialog.CheckPathExists = $true
        $dialog.Multiselect = $false
        $dialog.RestoreDirectory = $true
        if ($InitialDirectory -and (Test-Path -LiteralPath $InitialDirectory -PathType Container)) {
            $dialog.InitialDirectory = $InitialDirectory
        }
    }
    $selected = $null
    $placement = [KVMemPickerWindow]::new($owner.Handle)
    if ($dialog.ShowDialog($owner) -eq [Windows.Forms.DialogResult]::OK) {
        $selected = if ($Folder) { $dialog.SelectedPath } else { $dialog.FileName }
    }
    @{ path = $selected } | ConvertTo-Json -Compress
} finally {
    if ($placement) { $placement.Dispose() }
    $dialog.Dispose()
    $owner.Dispose()
}

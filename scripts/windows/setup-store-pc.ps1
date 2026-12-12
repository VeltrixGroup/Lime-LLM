<#
.SYNOPSIS
  Set this Windows PC up to run the store 24/7: always on, everything starts
  by itself after a restart, tuned for speed and stability.

.DESCRIPTION
  Run it with setup-store-pc.bat in the project folder (double-click; it
  asks for administrator rights). Safe to run again.

  Always on
    - never sleeps or hibernates; fast startup off, so a restart is a real
      restart,
    - Windows Update restarts the PC only between 23:00 and 06:00 (and
      everything comes back by itself).
  Starts by itself after a restart
    - signs this Windows user in automatically (the password is kept
      encrypted by Windows, the way Sysinternals Autologon does it) and locks
      the screen right away; everything keeps running behind the lock,
    - the StoreGuard task then starts Docker -> Postgres -> the app; it is
      installed if missing,
    - TeamViewer is set to start with Windows, so remote access survives a
      restart.
  Speed and stability
    - power plan "StoreGuard 24/7" (a copy of Ultimate Performance): CPU at
      full speed, no PCIe power saving (GPU) or USB power saving,
    - StoreGuard runs at normal priority: Task Scheduler's default is "below
      normal", which Docker and the app inherit, so any other program won
      the CPU over the cameras,
    - a crashed program closes at once instead of waiting on a "has stopped
      working" window, so StoreGuard's restart-on-crash kicks in.

  Not touched on purpose: antivirus, Windows updates themselves, visual
  effects - little to gain for the cameras, and real risk.

.PARAMETER Mode
  setup (default) | nolock (setup, without locking the screen after the
  automatic sign-in) | undo (turn all of it back off).
#>
param(
    [ValidateSet("setup", "nolock", "undo")]
    [string]$Mode = "setup"
)

# Not "Stop": with it, Windows PowerShell 5.1 turns any stderr line of a
# native command (powercfg) into a terminating error.
$ErrorActionPreference = "Continue"

$TaskName = "StoreGuard"
$LockTask = "StoreGuard-Lock"
$PlanName = "StoreGuard 24/7"
$GuidPattern = "[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}"
$Winlogon = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon"
$PasswordLess = "HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\PasswordLess\Device"
$WuPolicy = "HKLM:\SOFTWARE\Policies\Microsoft\Windows\WindowsUpdate"
$Saved = "HKLM:\SOFTWARE\StoreGuard\StorePcSetup"
$Wer = "HKLM:\SOFTWARE\Microsoft\Windows\Windows Error Reporting"

$me = [Security.Principal.WindowsPrincipal][Security.Principal.WindowsIdentity]::GetCurrent()
if (-not $me.IsInRole([Security.Principal.WindowsBuiltInRole]::Administrator)) {
    Write-Host "Needs administrator rights: double-click setup-store-pc.bat (it asks for them)." -ForegroundColor Red
    exit 1
}

# Windows' own APIs for checking a password and keeping it as an encrypted
# LSA secret (Winlogon reads the automatic sign-in password from there).
if (-not ("StoreGuardSignIn" -as [type])) {
    Add-Type -TypeDefinition @'
using System;
using System.ComponentModel;
using System.Runtime.InteropServices;

public static class StoreGuardSignIn {
    [StructLayout(LayoutKind.Sequential)]
    private struct LsaString {
        public ushort Length;
        public ushort MaximumLength;
        public IntPtr Buffer;
    }

    [StructLayout(LayoutKind.Sequential)]
    private struct LsaObjectAttributes {
        public int Length;
        public IntPtr RootDirectory;
        public IntPtr ObjectName;
        public uint Attributes;
        public IntPtr SecurityDescriptor;
        public IntPtr SecurityQualityOfService;
    }

    [DllImport("advapi32.dll")]
    private static extern uint LsaOpenPolicy(IntPtr systemName, ref LsaObjectAttributes attributes, uint access, out IntPtr policy);

    [DllImport("advapi32.dll")]
    private static extern uint LsaStorePrivateData(IntPtr policy, ref LsaString key, IntPtr data);

    [DllImport("advapi32.dll")]
    private static extern uint LsaClose(IntPtr policy);

    [DllImport("advapi32.dll")]
    private static extern int LsaNtStatusToWinError(uint status);

    [DllImport("advapi32.dll", SetLastError = true, CharSet = CharSet.Unicode)]
    private static extern bool LogonUser(string user, string domain, string password, int logonType, int provider, out IntPtr token);

    [DllImport("kernel32.dll")]
    private static extern bool CloseHandle(IntPtr handle);

    private const uint PolicyAllAccess = 0x000F0FFF;
    private const uint StatusObjectNameNotFound = 0xC0000034;

    // 0 when Windows accepts the password; else the Win32 error:
    // 1326 = wrong password, 1327 = account restriction (e.g. a blank password).
    public static int CheckPassword(string user, string domain, string password) {
        IntPtr token;
        if (LogonUser(user, domain, password, 2, 0, out token)) {
            CloseHandle(token);
            return 0;
        }
        return Marshal.GetLastWin32Error();
    }

    public static void StoreSecret(string key, string value) {
        Store(key, value);
    }

    public static void DeleteSecret(string key) {
        Store(key, null);
    }

    private static void Store(string key, string value) {
        LsaObjectAttributes attributes = new LsaObjectAttributes();
        attributes.Length = Marshal.SizeOf(typeof(LsaObjectAttributes));
        IntPtr policy;
        uint status = LsaOpenPolicy(IntPtr.Zero, ref attributes, PolicyAllAccess, out policy);
        if (status != 0) throw new Win32Exception(LsaNtStatusToWinError(status));
        IntPtr keyBuffer = Marshal.StringToHGlobalUni(key);
        IntPtr valueBuffer = IntPtr.Zero;
        IntPtr valueString = IntPtr.Zero;
        try {
            LsaString keyString = Wrap(keyBuffer, key.Length);
            if (value != null) {
                valueBuffer = Marshal.StringToHGlobalUni(value);
                valueString = Marshal.AllocHGlobal(Marshal.SizeOf(typeof(LsaString)));
                Marshal.StructureToPtr(Wrap(valueBuffer, value.Length), valueString, false);
            }
            status = LsaStorePrivateData(policy, ref keyString, valueString);
            // Deleting a secret that isn't there is fine.
            if (status != 0 && !(value == null && status == StatusObjectNameNotFound)) {
                throw new Win32Exception(LsaNtStatusToWinError(status));
            }
        } finally {
            if (valueBuffer != IntPtr.Zero) {
                for (int i = 0; i < value.Length * 2; i++) Marshal.WriteByte(valueBuffer, i, 0);
                Marshal.FreeHGlobal(valueBuffer);
            }
            if (valueString != IntPtr.Zero) Marshal.FreeHGlobal(valueString);
            Marshal.FreeHGlobal(keyBuffer);
            LsaClose(policy);
        }
    }

    private static LsaString Wrap(IntPtr buffer, int chars) {
        LsaString s = new LsaString();
        s.Buffer = buffer;
        s.Length = (ushort)(chars * 2);
        s.MaximumLength = (ushort)(chars * 2 + 2);
        return s;
    }
}
'@
}

$Results = New-Object System.Collections.Generic.List[object]

function Report([string]$Setting, [string]$Status, [string]$Detail = "") {
    $Results.Add([pscustomobject]@{ Setting = $Setting; Status = $Status; Detail = $Detail })
    $color = @{ "OK" = "Green"; "FAILED" = "Red"; "TO DO" = "Yellow" }[$Status]
    if (-not $color) { $color = "Gray" }
    Write-Host ("  {0,-7} {1}  {2}" -f $Status, $Setting, $Detail) -ForegroundColor $color
}

function Get-Status($outcomes) {
    if (@($outcomes) -contains $false) { return "FAILED" }
    return "OK"
}

# powercfg, quietly; $true when it worked.
function Invoke-PowerCfg {
    $null = & powercfg.exe @args 2>&1
    return ($LASTEXITCODE -eq 0)
}

function Set-Reg([string]$Path, [string]$Name, $Value, [string]$Type = "DWord") {
    try {
        # Only create a missing key: New-Item -Force on an existing one wipes its values.
        if (-not (Test-Path $Path)) { New-Item -Path $Path -Force -ErrorAction Stop | Out-Null }
        New-ItemProperty -Path $Path -Name $Name -Value $Value -PropertyType $Type -Force -ErrorAction Stop | Out-Null
        return $true
    } catch {
        Write-Host "          $Path\$Name : $($_.Exception.Message)" -ForegroundColor DarkGray
        return $false
    }
}

# The Windows user StoreGuard runs as: the task's user if it is installed,
# else whoever runs this.
function Get-AppUser {
    $id = ""
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($task) { $id = [string]$task.Principal.UserId }
    if (-not $id) {
        $id = "$env:USERDOMAIN\$env:USERNAME"
        # UAC may have been approved with another administrator's login: the
        # PC must sign in as the store user at the screen, not as that admin.
        $console = [string](Get-CimInstance Win32_ComputerSystem -ErrorAction SilentlyContinue).UserName
        if ($console -and $console -ne $id) {
            Write-Host "Windows is signed in as '$console', but this runs as '$id'." -ForegroundColor Red
            Write-Host "As '$console', run .\make.ps1 autostart-install first, then this setup again." -ForegroundColor Red
            exit 1
        }
    }
    if ($id -like "*\*") {
        $domain, $name = $id -split "\\", 2
    } elseif ($id -eq $env:USERNAME) {
        $domain = $env:USERDOMAIN
        $name = $id
    } else {
        $domain = $env:COMPUTERNAME
        $name = $id
    }
    if (-not $domain -or $domain -eq ".") { $domain = $env:COMPUTERNAME }
    return [pscustomobject]@{ Domain = $domain; Name = $name; Full = "$domain\$name" }
}

function Find-Plan {
    $line = powercfg.exe /list | Where-Object { $_ -like "*($PlanName)*" } | Select-Object -First 1
    if ($line -match $GuidPattern) { return $Matches[0] }
    return $null
}

function Read-Password([string]$Prompt) {
    $secure = Read-Host $Prompt -AsSecureString
    $bstr = [Runtime.InteropServices.Marshal]::SecureStringToBSTR($secure)
    try { return [Runtime.InteropServices.Marshal]::PtrToStringBSTR($bstr) }
    finally { [Runtime.InteropServices.Marshal]::ZeroFreeBSTR($bstr) }
}

function Enable-AutoSignIn($user) {
    $local = Get-LocalUser -Name $user.Name -ErrorAction SilentlyContinue
    if ($local -and [string]$local.PrincipalSource -eq "MicrosoftAccount") {
        # Windows' own dialog handles Microsoft accounts; "Require Windows Hello
        # sign-in" hides its checkbox, so turn that requirement off first.
        $hello = (Get-ItemProperty -Path $PasswordLess -ErrorAction SilentlyContinue).DevicePasswordLessBuildVersion
        if ($null -ne $hello) {
            if (-not (Get-ItemProperty -Path $Saved -ErrorAction SilentlyContinue).DevicePasswordLessBuildVersion) {
                $null = Set-Reg $Saved "DevicePasswordLessBuildVersion" $hello
            }
            $null = Set-Reg $PasswordLess "DevicePasswordLessBuildVersion" 0
        }
        Write-Host "  '$($user.Name)' signs in with a Microsoft account. In the window that opens now:" -ForegroundColor Yellow
        Write-Host "  untick 'Users must enter a user name and password to use this computer'," -ForegroundColor Yellow
        Write-Host "  press OK and type that account's password twice." -ForegroundColor Yellow
        Start-Process netplwiz
        Report "Automatic sign-in" "TO DO" "finish it in the window that opened (netplwiz)"
        return
    }

    # A leftover count would turn automatic sign-in off again after N sign-ins.
    Remove-ItemProperty -Path $Winlogon -Name "AutoLogonCount" -ErrorAction SilentlyContinue
    $current = Get-ItemProperty -Path $Winlogon -ErrorAction SilentlyContinue
    if ($current.AutoAdminLogon -eq "1" -and $current.DefaultUserName -eq $user.Name) {
        $again = Read-Host "  Automatic sign-in is already on for '$($user.Full)'. Type its password again? [y/N]"
        if ($again -notmatch "^\s*y") {
            Report "Automatic sign-in" "OK" "already on for $($user.Full)"
            return
        }
    }

    Write-Host "  After a restart Windows will sign '$($user.Full)' in by itself."
    Write-Host "  Type that user's Windows password (hidden; it is checked, then kept encrypted by Windows)."
    Write-Host "  Just press Enter if the account has no password."
    $password = $null
    for ($try = 1; $try -le 3; $try++) {
        $typed = Read-Password "  Password"
        $code = [StoreGuardSignIn]::CheckPassword($user.Name, $user.Domain, $typed)
        if ($code -eq 0 -or ($typed -eq "" -and $code -eq 1327)) { $password = $typed; break }
        if ($code -eq 1326) {
            Write-Host "  Wrong password ($try/3)." -ForegroundColor Yellow
            continue
        }
        if ($code -eq 1330 -or $code -eq 1907) {
            Report "Automatic sign-in" "FAILED" "the password has expired: change it (Ctrl+Alt+Del), then run the setup again"
            return
        }
        Write-Host "  Windows couldn't check it (error $code) - using it as typed." -ForegroundColor Yellow
        $password = $typed
        break
    }
    if ($null -eq $password) {
        Report "Automatic sign-in" "FAILED" "wrong password 3 times - run the setup again"
        return
    }

    $ok = @(
        (Set-Reg $Winlogon "AutoAdminLogon" "1" "String"),
        (Set-Reg $Winlogon "DefaultUserName" $user.Name "String"),
        (Set-Reg $Winlogon "DefaultDomainName" $user.Domain "String")
    )
    try {
        if ($password -eq "") {
            [StoreGuardSignIn]::DeleteSecret("DefaultPassword")
            $ok += (Set-Reg $Winlogon "DefaultPassword" "" "String")
        } else {
            # Never the plain-text DefaultPassword registry value.
            Remove-ItemProperty -Path $Winlogon -Name "DefaultPassword" -ErrorAction SilentlyContinue
            [StoreGuardSignIn]::StoreSecret("DefaultPassword", $password)
        }
    } catch {
        Write-Host "          $($_.Exception.Message)" -ForegroundColor DarkGray
        $ok += $false
    }
    $password = $null
    $typed = $null
    Report "Automatic sign-in" (Get-Status $ok) "$($user.Full), password kept encrypted (new Windows password = run this again)"
    # An expiring password (local accounts: 42 days by default) would stop the
    # automatic sign-in after a restart, with nobody there to type a new one.
    if ($local -and $local.PasswordExpires) {
        try {
            Set-LocalUser -Name $user.Name -PasswordNeverExpires $true -ErrorAction Stop
            Report "Password doesn't expire" "OK" "it would have expired on $($local.PasswordExpires.ToString('yyyy-MM-dd'))"
        } catch {
            Report "Password doesn't expire" "FAILED" $_.Exception.Message
        }
    }
}

function Set-LockAfterSignIn($user) {
    if ($Mode -eq "nolock") {
        Unregister-ScheduledTask -TaskName $LockTask -Confirm:$false -ErrorAction SilentlyContinue
        Report "Screen locks after automatic sign-in" "SKIPPED" "nolock: the desktop stays open"
        return
    }
    # Only after the automatic sign-in (it's on, and the PC just started), not
    # when someone signs in by hand. Single quotes: a bare comma would split
    # rundll32's argument.
    $command = "if ((Get-ItemProperty 'HKLM:\SOFTWARE\Microsoft\Windows NT\CurrentVersion\Winlogon').AutoAdminLogon -eq '1' -and ((Get-Date) - (Get-CimInstance Win32_OperatingSystem).LastBootUpTime).TotalMinutes -lt 10) { rundll32.exe 'user32.dll,LockWorkStation' }"
    try {
        $action = New-ScheduledTaskAction -Execute "powershell.exe" -Argument "-NoProfile -WindowStyle Hidden -Command `"$command`""
        $trigger = New-ScheduledTaskTrigger -AtLogOn -User $user.Full
        $principal = New-ScheduledTaskPrincipal -UserId $user.Full -LogonType Interactive -RunLevel Limited
        $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries `
            -ExecutionTimeLimit (New-TimeSpan -Minutes 2)
        Register-ScheduledTask -TaskName $LockTask -Action $action -Trigger $trigger -Principal $principal `
            -Settings $settings -Description "Lime AI: lock the screen after the automatic sign-in" `
            -Force -ErrorAction Stop | Out-Null
        Report "Screen locks after automatic sign-in" "OK" "cameras and the panel keep running behind the lock"
    } catch {
        Report "Screen locks after automatic sign-in" "FAILED" $_.Exception.Message
    }
}

function Set-AlwaysOnPower {
    $guid = Find-Plan
    if (-not $guid) {
        # Ultimate Performance where Windows has it, else High performance, else the current plan.
        foreach ($base in "e9a42b02-d5df-448d-aa00-03f14749eb61", "8c5e7fda-e8bf-4a96-9a85-cf2e5ae1fe5d", "SCHEME_CURRENT") {
            $out = powercfg.exe /duplicatescheme $base 2>$null
            if ($LASTEXITCODE -eq 0 -and "$out" -match $GuidPattern) { $guid = $Matches[0]; break }
        }
        if (-not $guid) {
            Report "Never sleeps" "FAILED" "powercfg could not create the '$PlanName' power plan"
            return
        }
        $null = Invoke-PowerCfg /changename $guid $PlanName "Always on, full speed (Lime AI / StoreGuard)"
    }
    if (-not (Invoke-PowerCfg /setactive $guid)) {
        Report "Never sleeps" "FAILED" "could not switch to the '$PlanName' power plan"
        return
    }

    $never = @(
        (Invoke-PowerCfg /change standby-timeout-ac 0),
        (Invoke-PowerCfg /change standby-timeout-dc 0),
        (Invoke-PowerCfg /change hibernate-timeout-ac 0),
        (Invoke-PowerCfg /change hibernate-timeout-dc 0),
        (Invoke-PowerCfg /setacvalueindex $guid SUB_SLEEP UNATTENDSLEEP 0),
        (Invoke-PowerCfg /hibernate off)
    )
    $tuning = [ordered]@{
        "CPU at full speed"     = (Invoke-PowerCfg /setacvalueindex $guid SUB_PROCESSOR PROCTHROTTLEMIN 100)
        "no PCIe power saving"  = (Invoke-PowerCfg /setacvalueindex $guid SUB_PCIEXPRESS ASPM 0)
        "no USB power saving"   = (Invoke-PowerCfg /setacvalueindex $guid "2a737441-1930-4402-8d77-b2bebba308a3" "48e6b7a6-50f5-4782-a5d4-53bb8f07e226" 0)
        "disks never stop"      = (Invoke-PowerCfg /change disk-timeout-ac 0)
    }
    # Re-apply the plan so the changed values take effect now.
    $null = Invoke-PowerCfg /setactive $guid

    Report "Never sleeps or hibernates" (Get-Status $never) "fast startup off too: a restart is a real restart"
    $failed = @($tuning.Keys | Where-Object { -not $tuning[$_] })
    if ($failed.Count) {
        Report "Power plan '$PlanName'" "FAILED" ("not available here: " + ($failed -join ", "))
    } else {
        Report "Power plan '$PlanName'" "OK" ($tuning.Keys -join ", ")
    }
}

function Set-NoSurpriseRestarts {
    # Not NoAutoRebootWithLoggedOnUsers: it only works with "Configure
    # Automatic Updates" = 4, and with automatic sign-in it would hold every
    # update restart until Windows forces one at a random time.
    $ok = @(
        (Set-Reg $WuPolicy "SetActiveHours" 1),
        (Set-Reg $WuPolicy "ActiveHoursStart" 6),
        (Set-Reg $WuPolicy "ActiveHoursEnd" 23)
    )
    Report "Windows Update restarts" (Get-Status $ok) "only 23:00-06:00, and everything comes back by itself"
}

function Set-NoCrashDialogs {
    Report "Crashed programs close at once" (Get-Status (Set-Reg $Wer "DontShowUI" 1)) "no 'has stopped working' window blocks StoreGuard's restart"
}

function Set-AppAutostart {
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if (-not $task) {
        Write-Host "  StoreGuard's autostart isn't installed yet - installing it now (uv sync, a few minutes)..."
        try { & (Join-Path $PSScriptRoot "install-autostart.ps1") }
        catch { Write-Host "          $($_.Exception.Message)" -ForegroundColor DarkGray }
        $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        if (-not $task) {
            Report "StoreGuard starts at sign-in" "FAILED" "run .\make.ps1 autostart-install and read its error"
            return
        }
    }
    Report "StoreGuard starts at sign-in" "OK" "Docker -> Postgres -> app, restarted if it stops"
    # Task Scheduler's default priority is 7 ("below normal"), and Docker
    # Desktop and the app inherit it. 4 = normal.
    $was = $task.Settings.Priority
    try {
        $task.Settings.Priority = 4
        Set-ScheduledTask -InputObject $task -ErrorAction Stop | Out-Null
        $note = if ($was -ge 7) { "was below normal; applies from its next start" } else { "normal" }
        Report "StoreGuard CPU priority" "OK" $note
    } catch {
        Report "StoreGuard CPU priority" "FAILED" $_.Exception.Message
    }
}

function Set-RemoteAccess {
    $tv = Get-Service -Name "TeamViewer*" -ErrorAction SilentlyContinue | Select-Object -First 1
    if (-not $tv) {
        Report "TeamViewer after a restart" "TO DO" "no TeamViewer service: install full TeamViewer and tick 'Start TeamViewer with Windows'"
        return
    }
    try {
        if ([string]$tv.StartType -ne "Automatic") { Set-Service -Name $tv.Name -StartupType Automatic -ErrorAction Stop }
        if ($tv.Status -ne "Running") { Start-Service -Name $tv.Name -ErrorAction Stop }
        Report "TeamViewer after a restart" "OK" "service starts with Windows; in TeamViewer also tick Options > General > Start TeamViewer with Windows"
    } catch {
        Report "TeamViewer after a restart" "FAILED" $_.Exception.Message
    }
}

function Invoke-Undo {
    Write-Host "Turning the 24/7 setup back off..." -ForegroundColor Cyan
    $ok = @(Set-Reg $Winlogon "AutoAdminLogon" "0" "String")
    Remove-ItemProperty -Path $Winlogon -Name "DefaultPassword" -ErrorAction SilentlyContinue
    try { [StoreGuardSignIn]::DeleteSecret("DefaultPassword") } catch { $ok += $false }
    Report "Automatic sign-in" (Get-Status $ok) "off: Windows asks for the password again"
    $hello = (Get-ItemProperty -Path $Saved -ErrorAction SilentlyContinue).DevicePasswordLessBuildVersion
    if ($null -ne $hello) { $null = Set-Reg $PasswordLess "DevicePasswordLessBuildVersion" $hello }
    Remove-Item -Path $Saved -Recurse -ErrorAction SilentlyContinue
    Unregister-ScheduledTask -TaskName $LockTask -Confirm:$false -ErrorAction SilentlyContinue
    Report "Screen lock task" "OK" "removed"

    $guid = Find-Plan
    $ok = @(Invoke-PowerCfg /setactive SCHEME_BALANCED)
    if ($guid) { $ok += (Invoke-PowerCfg /delete $guid) }
    $null = Invoke-PowerCfg /hibernate on
    Report "Power plan" (Get-Status $ok) "back to Balanced, which sleeps after its own timeout"

    foreach ($value in @(
        @($WuPolicy, "SetActiveHours"),
        @($WuPolicy, "ActiveHoursStart"), @($WuPolicy, "ActiveHoursEnd"), @($Wer, "DontShowUI")
    )) {
        Remove-ItemProperty -Path $value[0] -Name $value[1] -ErrorAction SilentlyContinue
    }
    Report "Windows Update restarts, crash windows" "OK" "back to Windows' defaults"
    Write-Host ""
    Write-Host "StoreGuard itself still starts at sign-in. To remove that too: .\make.ps1 autostart-remove"
}

if ($Mode -eq "undo") {
    Invoke-Undo
    exit 0
}

$user = Get-AppUser
Write-Host ""
Write-Host "Lime AI / StoreGuard: setting this PC up to run 24/7" -ForegroundColor Cyan
Write-Host ""
Write-Host "1/6  Automatic sign-in after a restart" -ForegroundColor Cyan
Enable-AutoSignIn $user
Set-LockAfterSignIn $user
Write-Host "2/6  Power: always on, full speed" -ForegroundColor Cyan
Set-AlwaysOnPower
Write-Host "3/6  Windows Update" -ForegroundColor Cyan
Set-NoSurpriseRestarts
Write-Host "4/6  Crash windows" -ForegroundColor Cyan
Set-NoCrashDialogs
Write-Host "5/6  StoreGuard autostart" -ForegroundColor Cyan
Set-AppAutostart
Write-Host "6/6  Remote access" -ForegroundColor Cyan
Set-RemoteAccess

Write-Host ""
$Results | Format-Table -AutoSize -Wrap | Out-Host
Write-Host "Only you can do this one, in the BIOS/UEFI (press Del or F2 while the PC starts):" -ForegroundColor Yellow
Write-Host "  'Restore on AC Power Loss' (also called 'AC Back' or 'After Power Failure') -> Power On," -ForegroundColor Yellow
Write-Host "  so the PC switches itself back on after a power cut." -ForegroundColor Yellow
Write-Host ""

$failed = @($Results | Where-Object { $_.Status -eq "FAILED" })
$todo = @($Results | Where-Object { $_.Status -eq "TO DO" })
if ($failed.Count) {
    Write-Host "$($failed.Count) step(s) FAILED - see the table above." -ForegroundColor Red
    exit 1
}
if ($todo.Count) {
    # E.g. without TeamViewer starting with Windows, a restart cuts remote access.
    Write-Host "Do the TO DO step(s) in the table first, then restart the PC to test." -ForegroundColor Yellow
    exit 0
}
$answer = Read-Host "Restart now to test it? Everything should come back by itself in 2-3 minutes [y/N]"
if ($answer -match "^\s*y") {
    shutdown.exe /r /t 15 /c "Lime AI setup: test restart"
    Write-Host "Restarting in 15 seconds (to cancel: shutdown /a)."
}

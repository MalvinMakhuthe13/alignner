# Alignner — one-command setup for Windows.
#
#   Press Win+R, paste this line, press Enter:
#   powershell -ExecutionPolicy Bypass -c "irm https://raw.githubusercontent.com/MalvinMakhuthe13/alignner/main/desktop/get.ps1 | iex"
#
# It installs Python if it's missing (just for you, no admin), downloads
# Alignner into %LOCALAPPDATA%\Alignner, installs what it needs and puts an
# "Alignner" icon on the desktop and in the Start menu. After that, just
# double-click the icon: it updates itself from GitHub every time it opens.
# Running this again repairs / reinstalls; your settings and logs are kept.

$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'          # much faster downloads
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12
$Repo = 'MalvinMakhuthe13/alignner'
$Dest = Join-Path $env:LOCALAPPDATA 'Alignner'

function Say($t) { Write-Host "  $t" -ForegroundColor Cyan }
function Fail($t) { Write-Host "  $t" -ForegroundColor Red; Read-Host '  Press Enter to close'; exit 1 }

Write-Host ''
Write-Host '  Alignner setup' -ForegroundColor White
Write-Host '  ==============' -ForegroundColor White

# ---- 1. Python 3.10+ ---------------------------------------------------------
function Find-Python {
    $cands = New-Object System.Collections.Generic.List[string]
    # every Python the py launcher knows about
    $pyl = Get-Command py -ErrorAction SilentlyContinue
    if ($pyl) {
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $lines = & $pyl.Source -0p 2>&1
        $ErrorActionPreference = $old
        foreach ($l in $lines) { if ("$l" -match '([A-Za-z]:\\[^\r\n]*python\.exe)') { $cands.Add($Matches[1].Trim()) } }
    }
    $cmd = Get-Command python -ErrorAction SilentlyContinue
    if ($cmd -and $cmd.Source -notlike '*WindowsApps*') { $cands.Add($cmd.Source) }
    foreach ($pat in @("$env:LOCALAPPDATA\Programs\Python\Python3*\python.exe", "$env:ProgramFiles\Python3*\python.exe",
                       "${env:ProgramFiles(x86)}\Python3*\python.exe", "C:\Python3*\python.exe")) {
        Get-ChildItem $pat -ErrorAction SilentlyContinue | ForEach-Object { $cands.Add($_.FullName) }
    }
    foreach ($p in ($cands | Select-Object -Unique)) {
        if (-not (Test-Path $p)) { continue }
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        $v = & $p -c 'import sys; print(sys.version_info[0]*100+sys.version_info[1])' 2>$null
        $ErrorActionPreference = $old
        $n = 0; [int]::TryParse("$v".Trim(), [ref]$n) | Out-Null
        Write-Host "    found $p (version code $n)" -ForegroundColor DarkGray
        if ($n -ge 310 -and $n -le 314) { return $p }
    }
    return $null
}

Say 'Looking for Python...'
$py = Find-Python
if (-not $py) {
    Say 'Installing Python 3.12 (just for you, no admin needed)...'
    $why = @()
    $winget = Get-Command winget -ErrorAction SilentlyContinue
    if ($winget) {
        Say '  trying winget...'
        $old = $ErrorActionPreference; $ErrorActionPreference = 'Continue'
        & winget install -e --id Python.Python.3.12 --scope user --silent --accept-package-agreements --accept-source-agreements 2>&1 | Out-Host
        $why += "winget exit code $LASTEXITCODE"
        $ErrorActionPreference = $old
        $py = Find-Python
    } else { $why += 'winget not available' }
    if (-not $py) {
        Say '  downloading the installer from python.org...'
        $inst = Join-Path $env:TEMP 'python-3.12-installer.exe'
        try {
            Invoke-WebRequest 'https://www.python.org/ftp/python/3.12.8/python-3.12.8-amd64.exe' -OutFile $inst -UseBasicParsing
            Say '  running the Python installer (1-3 minutes)...'
            $proc = Start-Process $inst -ArgumentList '/quiet', 'InstallAllUsers=0', 'PrependPath=1', 'Include_launcher=1', 'Include_tcltk=1', 'Include_test=0' -Wait -PassThru
            $why += "python.org installer exit code $($proc.ExitCode)"
        } catch { $why += "python.org download/installer failed: $($_.Exception.Message)" }
        Remove-Item $inst -ErrorAction SilentlyContinue
        $py = Find-Python
    }
    if (-not $py) {
        Write-Host ''
        foreach ($w in $why) { Write-Host "    $w" -ForegroundColor Yellow }
        Fail 'Python could not be installed automatically (details above). Install Python 3.12 from python.org (tick "Add python.exe to PATH"), then run this again.'
    }
}
Say "Python: $py"

# ---- 2. Alignner itself --------------------------------------------------------
$git = Get-Command git -ErrorAction SilentlyContinue
if ((Test-Path (Join-Path $Dest '.git')) -and $git) {
    Say 'Updating Alignner (git)...'
    & git -C $Dest pull --ff-only --quiet
} elseif ($git -and -not (Test-Path $Dest)) {
    Say 'Downloading Alignner (git)...'
    & git clone --depth 1 "https://github.com/$Repo.git" $Dest --quiet
} else {
    Say 'Downloading Alignner...'
    $tmp = Join-Path $env:TEMP ('alignner_' + [guid]::NewGuid().ToString('N'))
    New-Item -ItemType Directory -Path $tmp | Out-Null
    $zip = Join-Path $tmp 'main.zip'
    Invoke-WebRequest "https://codeload.github.com/$Repo/zip/refs/heads/main" -OutFile $zip -UseBasicParsing
    Expand-Archive $zip -DestinationPath $tmp -Force
    $top = Get-ChildItem $tmp -Directory | Select-Object -First 1
    New-Item -ItemType Directory -Path $Dest -Force | Out-Null
    # robocopy merges into an existing install and never touches .venv
    & robocopy $top.FullName $Dest /E /XD .venv .git /NFL /NDL /NJH /NJS /NP | Out-Null
    if ($LASTEXITCODE -ge 8) { Fail 'Could not copy the Alignner files.' }
    $global:LASTEXITCODE = 0
    try {
        $sha = Invoke-RestMethod "https://api.github.com/repos/$Repo/commits/main" -Headers @{ Accept = 'application/vnd.github.sha'; 'User-Agent' = 'alignner-setup' }
        Set-Content -Path (Join-Path $Dest '.alignner_version') -Value $sha -NoNewline
    } catch {}
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
if (-not (Test-Path (Join-Path $Dest 'app.py'))) { Fail "Download failed - check your internet connection." }

# ---- 3. Private Python environment + requirements ----------------------------
$venvPy = Join-Path $Dest '.venv\Scripts\python.exe'
if (-not (Test-Path $venvPy)) {
    Say "Creating Alignner's Python environment..."
    & $py -m venv (Join-Path $Dest '.venv')
}
Say 'Installing what Alignner needs (a few minutes the first time)...'
& $venvPy -m pip install --disable-pip-version-check -q --upgrade pip
& $venvPy -m pip install --disable-pip-version-check -q -r (Join-Path $Dest 'requirements.txt')
if ($LASTEXITCODE -ne 0) { Fail 'Install failed - check your internet connection and run this again.' }
# a native app window (falls back to an Edge/Chrome app window if this fails)
& $venvPy -m pip install --disable-pip-version-check -q pywebview 2>$null | Out-Null

# requirements are installed: tell the launcher so it doesn't redo it on first start
$home_ = Join-Path $env:USERPROFILE '.alignner'
New-Item -ItemType Directory -Path $home_ -Force | Out-Null
$hash = (Get-FileHash (Join-Path $Dest 'requirements.txt') -Algorithm SHA256).Hash.ToLower()
Set-Content -Path (Join-Path $home_ 'requirements.sha256') -Value $hash -NoNewline

# ---- 4. Icons -------------------------------------------------------------------
& powershell -NoProfile -ExecutionPolicy Bypass -File (Join-Path $Dest 'desktop\make_shortcuts.ps1') -Root $Dest

Write-Host ''
Write-Host '  Done! Double-click "Alignner" on your desktop (or Start menu) any time.' -ForegroundColor Green
Write-Host '  It updates itself from GitHub every time it opens.' -ForegroundColor Green
Write-Host ''
Start-Process (Join-Path $Dest '.venv\Scripts\pythonw.exe') -ArgumentList ('"' + (Join-Path $Dest 'desktop\alignner_desktop.py') + '"') -WorkingDirectory $Dest

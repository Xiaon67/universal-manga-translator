param(
    [ValidateSet("Auto", "Edge", "Chrome", "Firefox")]
    [string]$Browser = "Auto",
    [switch]$ForcePermission
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $PSScriptRoot
$ExtDist = Join-Path $Root "extension_dist"
$ChromDir = Join-Path $ExtDist "chromium"
$FirefoxDir = Join-Path $ExtDist "firefox"

if (-not $ForcePermission) {
    $ans = Read-Host "Universal Manga Translator asks permission to install its browser extension in your browser ($Browser). Proceed? [Y/N]"
    if ($ans -notmatch '^(y|yes)$') {
        Write-Host "Installation cancelled by user." -ForegroundColor Yellow
        exit 0
    }
}

New-Item -ItemType Directory -Force -Path $ChromDir, $FirefoxDir | Out-Null
$SrcExt = Join-Path $Root "extension"
Get-ChildItem $SrcExt -Recurse -File | ForEach-Object {
    $rel = $_.FullName.Substring($SrcExt.Length).TrimStart('\', '/')
    if ($rel -eq "manifest.firefox.json") {
        Copy-Item $_.FullName (Join-Path $FirefoxDir "manifest.json") -Force
    } elseif ($rel -eq "manifest.json") {
        Copy-Item $_.FullName (Join-Path $ChromDir "manifest.json") -Force
    } else {
        $cDst = Join-Path $ChromDir $rel
        $fDst = Join-Path $FirefoxDir $rel
        New-Item -ItemType Directory -Force -Path (Split-Path $cDst) | Out-Null
        New-Item -ItemType Directory -Force -Path (Split-Path $fDst) | Out-Null
        Copy-Item $_.FullName $cDst -Force
        Copy-Item $_.FullName $fDst -Force
    }
}

function Find-Browser($paths) {
    foreach ($p in $paths) { if (Test-Path $p) { return $p } }
    return $null
}

$EdgeExe = Find-Browser @("${env:ProgramFiles(x86)}\Microsoft\Edge\Application\msedge.exe", "$env:ProgramFiles\Microsoft\Edge\Application\msedge.exe")
$ChromeExe = Find-Browser @("$env:ProgramFiles\Google\Chrome\Application\chrome.exe", "${env:ProgramFiles(x86)}\Google\Chrome\Application\chrome.exe", "$env:LOCALAPPDATA\Google\Chrome\Application\chrome.exe")
$FirefoxExe = Find-Browser @("$env:ProgramFiles\Mozilla Firefox\firefox.exe", "${env:ProgramFiles(x86)}\Mozilla Firefox\firefox.exe")

$Installed = $false

if (($Browser -eq "Auto" -or $Browser -eq "Edge") -and $EdgeExe) {
    $Prof = Join-Path $ExtDist "edge_profile"
    New-Item -ItemType Directory -Force -Path $Prof | Out-Null
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $Wsh = New-Object -ComObject WScript.Shell
    $Sc = $Wsh.CreateShortcut((Join-Path $Desktop "Manga Reader (Edge).lnk"))
    $Sc.TargetPath = $EdgeExe
    $Sc.Arguments = "--enable-unsafe-extension-debugging --user-data-dir=`"$Prof`" --no-first-run"
    $Sc.Save()
    Set-Clipboard -Value $ChromDir
    Write-Host "[OK] Staged Edge MV3 extension at: $ChromDir (copied to clipboard) and created Desktop shortcut." -ForegroundColor Green
    $Installed = $true
}

if (($Browser -eq "Auto" -or $Browser -eq "Chrome") -and $ChromeExe) {
    $Prof = Join-Path $ExtDist "chrome_profile"
    New-Item -ItemType Directory -Force -Path $Prof | Out-Null
    $Desktop = [Environment]::GetFolderPath("Desktop")
    $Wsh = New-Object -ComObject WScript.Shell
    $Sc = $Wsh.CreateShortcut((Join-Path $Desktop "Manga Reader (Chrome).lnk"))
    $Sc.TargetPath = $ChromeExe
    $Sc.Arguments = "--enable-unsafe-extension-debugging --user-data-dir=`"$Prof`" --no-first-run"
    $Sc.Save()
    Set-Clipboard -Value $ChromDir
    Write-Host "[OK] Staged Chrome MV3 extension at: $ChromDir (copied to clipboard) and created Desktop shortcut." -ForegroundColor Green
    $Installed = $true
}

if (($Browser -eq "Auto" -or $Browser -eq "Firefox") -and $FirefoxExe) {
    $FfManifest = Join-Path $FirefoxDir "manifest.json"
    Set-Clipboard -Value $FfManifest
    Write-Host "[OK] Firefox MV3 extension staged at: $FfManifest (copied to clipboard)." -ForegroundColor Green
    if (Get-Command web-ext -ErrorAction SilentlyContinue) {
        Start-Process web-ext -ArgumentList "run --source-dir `"$FirefoxDir`" --firefox `"$FirefoxExe`""
    } else {
        Write-Host "Opening Firefox about:debugging -> click 'Load Temporary Add-on' and paste Ctrl+V." -ForegroundColor Cyan
        Start-Process $FirefoxExe -ArgumentList "about:debugging#/runtime/this-firefox"
    }
    $Installed = $true
}

if (-not $Installed) {
    Write-Warning "No matching browser executable found."
}

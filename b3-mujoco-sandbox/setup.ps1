[CmdletBinding()]
param([string]$DemoRoot="",[string]$Python="",[switch]$Fresh,[switch]$NoInstall)
$ErrorActionPreference='Stop'
Set-Location -LiteralPath $PSScriptRoot
if(!$DemoRoot){$DemoRoot=Join-Path ([Environment]::GetFolderPath('Desktop')) ([string][char]0x5DE5+[char]0x521B)}
$old=Join-Path $DemoRoot '.venv-yolo\Scripts\python.exe'
$py=Join-Path $PSScriptRoot '.venv\Scripts\python.exe'
function Check([string]$stage){if($LASTEXITCODE -ne 0){throw "Failed: $stage ($LASTEXITCODE)"}}
if(!(Test-Path -LiteralPath $py)){
    if(!$Python -and (Test-Path -LiteralPath $old)){$Python=$old}
    if(!$Python){
        $launcher=Get-Command py.exe -ErrorAction SilentlyContinue
        if($launcher){$Python=(& $launcher.Source -3.12 -c "import sys;print(sys.executable)") }
        if(!$Python){$Python=(Get-Command python.exe -ErrorAction Stop).Source}
    }
    & $Python -B -I -c "import sys; assert (3,11)<=sys.version_info[:2]<=(3,13) and sys.maxsize>2**32, 'Need 64-bit Python 3.11 to 3.13'"
    Check 'Python'
    & $Python -m venv .venv
    Check 'venv'
    if(!$Fresh -and $Python -eq $old){
        # Plain path only; do not install into or edit the demo environment.
        $site=Join-Path $DemoRoot '.venv-yolo\Lib\site-packages'
        if(Test-Path -LiteralPath $site){
            & $py -I -c "import sys,pathlib,sysconfig; pathlib.Path(sysconfig.get_path('purelib'),'b3_parent.pth').write_text(sys.argv[1]+'\n',encoding='locale')" $site
            Check 'existing dependencies'
        }
    }
}
if(!$NoInstall){
    & $py -m pip install --disable-pip-version-check -r requirements.txt
    Check 'pip'
}
& $py -m b3 doctor
Check 'smoke test'
Write-Output 'Ready. Use .\.venv\Scripts\python.exe -m b3 view --camera free'


; IBKW Game Center Studio - Windows installer (Inno Setup 6). packaging/build.py fills in the @...@ values.
; Per-user install (no administrator rights): %LOCALAPPDATA%\Programs\IBKW Game Center Studio

#define Name "IBKW Game Center Studio"
#define Version "@VERSION@"

[Setup]
AppId={{6F1C2B9E-3D4A-4E57-9B1C-1BADA55E2026}
AppName={#Name}
AppVersion={#Version}
AppPublisher=IBK Währing
DefaultDirName={localappdata}\Programs\{#Name}
DefaultGroupName={#Name}
PrivilegesRequired=lowest
DisableProgramGroupPage=yes
LicenseFile=@LICENSE@
OutputDir=@DIST@
OutputBaseFilename=@OUTNAME@
SetupIconFile=@ROOT@\studio.ico
UninstallDisplayIcon={app}\studio.ico
Compression=lzma2/max
SolidCompression=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
WizardStyle=modern

[Tasks]
Name: "desktopicon"; Description: "Icon on the desktop"; GroupDescription: "Icons:"
Name: "addpath"; Description: "The gcs command in the terminal (adds the Studio's folder to PATH)"; GroupDescription: "Command line:"; Flags: unchecked

[Registry]
Root: HKCU; Subkey: "Environment"; ValueType: expandsz; ValueName: "Path"; ValueData: "{olddata};{app}"; Tasks: addpath; Check: NeedsAddPath(ExpandConstant('{app}'))

[Code]
function NeedsAddPath(Dir: string): Boolean;
var
  Path: string;
begin
  if not RegQueryStringValue(HKEY_CURRENT_USER, 'Environment', 'Path', Path) then
  begin
    Result := True;
    exit;
  end;
  Result := Pos(';' + Uppercase(Dir) + ';', ';' + Uppercase(Path) + ';') = 0;
end;

[Files]
Source: "@ROOT@\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{group}\{#Name}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\gcs\bootstrap.py"""; WorkingDir: "{app}"; IconFilename: "{app}\studio.ico"; AppUserModelID: "IBKW.GameCenterStudio"
Name: "{autodesktop}\{#Name}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\gcs\bootstrap.py"""; WorkingDir: "{app}"; IconFilename: "{app}\studio.ico"; AppUserModelID: "IBKW.GameCenterStudio"; Tasks: desktopicon

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\app\gcs\bootstrap.py"""; Description: "Start {#Name}"; Flags: nowait postinstall skipifsilent

[UninstallDelete]
Type: filesandordirs; Name: "{app}\app"

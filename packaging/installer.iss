; Inno Setup script: packs dist\RAWDeveloper into the single file dist\RAWDeveloper-Setup.exe
#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif

[Setup]
AppId={{9F5BE18C-BF38-4E10-A459-EAC3037F347F}
AppName=RAW Developer
AppVersion={#AppVersion}
AppVerName=RAW Developer {#AppVersion}
AppPublisher=FellerBuncher
AppPublisherURL=https://github.com/FellerBuncher/RAW-Developer
DefaultDirName={autopf}\RAW Developer
DisableProgramGroupPage=yes
; No administrator rights needed: installs for you alone, unless you choose all users.
PrivilegesRequired=lowest
PrivilegesRequiredOverridesAllowed=dialog
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
OutputDir=..\dist
OutputBaseFilename=RAWDeveloper-Setup
SetupIconFile=icon.ico
UninstallDisplayIcon={app}\RAWDeveloper.exe
UninstallDisplayName=RAW Developer
Compression=lzma2/max
SolidCompression=yes
WizardStyle=modern
CloseApplications=yes

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[InstallDelete]
; Parts of an older version must not linger next to the new one.
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "..\dist\RAWDeveloper\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\RAW Developer"; Filename: "{app}\RAWDeveloper.exe"
Name: "{autodesktop}\RAW Developer"; Filename: "{app}\RAWDeveloper.exe"; Tasks: desktopicon

[Registry]
; Where RAW Sorter finds the app.
Root: HKA; Subkey: "Software\Microsoft\Windows\CurrentVersion\App Paths\RAWDeveloper.exe"; ValueType: string; ValueName: ""; ValueData: "{app}\RAWDeveloper.exe"; Flags: uninsdeletekey

[Run]
Filename: "{app}\RAWDeveloper.exe"; Description: "{cm:LaunchProgram,RAW Developer}"; Flags: nowait postinstall skipifsilent
; An update from inside the app runs this installer silently and may ask to start the new version.
Filename: "{app}\RAWDeveloper.exe"; Flags: nowait; Check: ParamIsOne('RELAUNCH')

[Code]
function ParamIsOne(Name: String): Boolean;
begin
  Result := ExpandConstant('{param:' + Name + '|0}') = '1';
end;

{ Is the installed program still running? Its .exe cannot be opened for writing then. }
function StillRunning(Path: String): Boolean;
var
  Stream: TFileStream;
begin
  Result := False;
  if FileExists(Path) then
  try
    Stream := TFileStream.Create(Path, fmOpenReadWrite);
    Stream.Free;
  except
    Result := True;
  end;
end;

{ The app starts this update while it is closing: wait until it is gone. }
function PrepareToInstall(var NeedsRestart: Boolean): String;
var
  Waited: Integer;
  Path: String;
begin
  Path := ExpandConstant('{app}\RAWDeveloper.exe');
  if ParamIsOne('UPDATE') then
    while StillRunning(Path) and (Waited < 60) do
    begin
      Sleep(500);
      Waited := Waited + 1;
    end;
  if ParamIsOne('UPDATE') and StillRunning(Path) then
    Result := 'RAW Developer is still running.';
end;

[UninstallDelete]
Type: filesandordirs; Name: "{app}"

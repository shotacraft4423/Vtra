; Inno Setup script for Vtra (ぶいとら！)
; Compile with: iscc installer\vtra.iss
; Produces dist_installer\VtraSetup.exe — a single file the user can
; double-click to install the app (no Python, no admin rights needed).

#define MyAppName "Vtra"
#define MyAppNameJP "ぶいとら！"
#define MyAppVersion "5.1.0"
#define MyAppPublisher "Vtra Project"
#define MyAppExeName "Vtra.exe"

[Setup]
AppId={{7D6C9C2E-3B7E-4C2A-9C10-56F1A2E3B901}
AppName={#MyAppNameJP}
AppVersion={#MyAppVersion}
AppPublisher={#MyAppPublisher}
AppVerName={#MyAppNameJP} {#MyAppVersion}
DefaultDirName={localappdata}\Programs\Vtra
DefaultGroupName={#MyAppNameJP}
DisableProgramGroupPage=yes
UninstallDisplayIcon={app}\{#MyAppExeName}
OutputDir=..\dist_installer
OutputBaseFilename=VtraSetup
SetupIconFile=assets\vtra.ico
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
PrivilegesRequired=lowest

[Languages]
Name: "japanese"; MessagesFile: "compiler:Languages\Japanese.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\dist\Vtra\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "..\src\README.pdf"; DestDir: "{app}"; DestName: "取扱説明書.pdf"; Flags: ignoreversion

[Icons]
Name: "{group}\{#MyAppNameJP}"; Filename: "{app}\{#MyAppExeName}"
Name: "{group}\取扱説明書"; Filename: "{app}\取扱説明書.pdf"
Name: "{group}\{cm:UninstallProgram,{#MyAppNameJP}}"; Filename: "{uninstallexe}"
Name: "{autodesktop}\{#MyAppNameJP}"; Filename: "{app}\{#MyAppExeName}"; Tasks: desktopicon

[Run]
Filename: "{app}\{#MyAppExeName}"; Description: "{cm:LaunchProgram,{#MyAppNameJP}}"; Flags: nowait postinstall skipifsilent

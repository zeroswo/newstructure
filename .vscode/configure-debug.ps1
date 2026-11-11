$ErrorActionPreference = 'Stop'
$configRoot = $PSScriptRoot
$projectRoot = (Get-Item -LiteralPath (Join-Path $configRoot '..')).FullName
$kit = Get-Content -LiteralPath (Join-Path $configRoot 'cmake-kits.json') -Raw | ConvertFrom-Json | Select-Object -First 1
$settings = Get-Content -LiteralPath (Join-Path $configRoot 'settings.json') -Raw | ConvertFrom-Json

$environmentLines = & $env:ComSpec /d /s /c "`"call `"$configRoot\msvc-qt-env.cmd`" && set`""
if ($LASTEXITCODE -ne 0) { throw 'MSVC/Qt environment initialization failed.' }
foreach ($environmentLine in $environmentLines) {
    if ($environmentLine -match '^([^=]+)=(.*)$') {
        [Environment]::SetEnvironmentVariable($Matches[1], $Matches[2], 'Process')
    }
}

$buildDirectory = $settings.'cmake.buildDirectory'.Replace('${workspaceFolder}', $projectRoot).Replace('${buildType}', 'Debug')
$configureArguments = @(
    '-S', $projectRoot,
    '-B', $buildDirectory,
    '-G', 'Ninja',
    '-DCMAKE_BUILD_TYPE=Debug',
    "-DCMAKE_C_COMPILER=$($kit.compilers.C)",
    "-DCMAKE_CXX_COMPILER=$($kit.compilers.CXX)"
)
foreach ($property in $kit.cmakeSettings.PSObject.Properties) {
    $configureArguments += "-D$($property.Name)=$($property.Value)"
}
foreach ($property in $settings.'cmake.configureSettings'.PSObject.Properties) {
    $configureArguments += "-D$($property.Name)=$($property.Value)"
}

& $settings.'cmake.cmakePath' @configureArguments
exit $LASTEXITCODE

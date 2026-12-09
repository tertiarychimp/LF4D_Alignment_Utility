param(
  [Parameter(Mandatory)][string]$StageDirectory,
  [Parameter(Mandatory)][string]$InputCzi
)

$ErrorActionPreference = 'Stop'
$stage = (Resolve-Path -LiteralPath $StageDirectory).Path
$input = Get-Item -LiteralPath $InputCzi
if ($input.Extension -ine '.czi') { throw 'InputCzi must be a CZI.' }
$manifestPath = Join-Path $stage 'tile_manifest.json'
if (!(Test-Path -LiteralPath $manifestPath)) { throw "Tile manifest was not found: $manifestPath" }

$manifest = Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json
if (@($manifest.tile_files).Count -lt 1) { throw 'Tile manifest has no tiles.' }
$manifest.tile_files = @($manifest.tile_files | ForEach-Object {
  $path = Join-Path $stage ('tiles\' + [IO.Path]::GetFileName($_))
  if (!(Test-Path -LiteralPath $path)) { throw "Missing staging tile: $path" }
  $path
})

$stamp = Get-Date -Format 'yyyyMMddHHmm'
$target = Join-Path $input.Directory.FullName ("{0}_output_{1}.czi" -f $input.BaseName, $stamp)
if (Test-Path -LiteralPath $target) { throw "Refusing to overwrite existing output: $target" }
$manifest.output_czi = $target
$manifest.result_json = $target + '.json'
$manifest | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $manifestPath -Encoding utf8

$projectRoot = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $projectRoot 'tools\run_zen_workspace_macro.py'
$macro = Join-Path $projectRoot 'zen_macros\AssembleFusedTilesZeroCopy.py'
python $runner $macro --timeout 60 --tile-manifest $manifestPath
if (!(Test-Path -LiteralPath $target)) { throw 'ZEN compositor did not produce final CZI.' }
$resultPath = $target + '.json'
if (!(Test-Path -LiteralPath $resultPath)) { throw 'ZEN compositor did not produce a validation result.' }
$result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
if (@($result.verified_tile_starts_xy_px.PSObject.Properties).Count -ne @($manifest.columns).Count) {
  throw 'ZEN compositor did not validate every final tile placement.'
}
Write-Output $target

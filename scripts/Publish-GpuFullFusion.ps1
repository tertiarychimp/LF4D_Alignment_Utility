param(
  [Parameter(Mandatory)][string]$StageDirectory,
  [Parameter(Mandatory)][string]$OutputCzi
)

$ErrorActionPreference = 'Stop'
$stage = (Resolve-Path -LiteralPath $StageDirectory).Path
$sourceManifest = Join-Path $stage 'tile_manifest.json'
if (!(Test-Path -LiteralPath $sourceManifest)) { throw "GPU tile manifest not found: $sourceManifest" }
if (Test-Path -LiteralPath $OutputCzi) { throw "Refusing to overwrite existing output: $OutputCzi" }

$manifest = Get-Content -LiteralPath $sourceManifest -Raw | ConvertFrom-Json
$manifest.tile_files = @($manifest.tile_files | ForEach-Object {
  Join-Path $stage ('tiles\\' + [IO.Path]::GetFileName($_))
})
$manifest.output_czi = $OutputCzi
$manifest.result_json = $OutputCzi + '.json'
$zenManifest = Join-Path $stage 'zen_assembly_manifest.json'
$manifest | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $zenManifest -Encoding utf8

$projectRoot = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $projectRoot 'tools\run_zen_workspace_macro.py'
$macro = Join-Path $projectRoot 'zen_macros\AssembleFusedTilesZeroCopy.py'
python $runner $macro --timeout 60 --tile-manifest $zenManifest
if (!(Test-Path -LiteralPath $OutputCzi)) { throw 'ZEN compositor did not produce final CZI.' }
if (!(Test-Path -LiteralPath ($OutputCzi + '.json'))) { throw 'ZEN compositor did not produce validation JSON.' }
$result = Get-Content -LiteralPath ($OutputCzi + '.json') -Raw | ConvertFrom-Json
if (@($result.verified_tile_starts_xy_px.PSObject.Properties).Count -ne @($manifest.columns).Count) {
  throw 'ZEN compositor did not validate every final tile placement.'
}
Write-Output $OutputCzi

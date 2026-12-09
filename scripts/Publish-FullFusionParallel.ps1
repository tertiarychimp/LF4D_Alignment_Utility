param(
  [Parameter(Mandatory)][string]$InputCzi,
  [Parameter(Mandatory)][int]$RegistrationChannel,
  [Nullable[int]]$Workers = $null,
  [string]$NvmeStageRoot = 'C:\TempFusionFolder',
  [Nullable[int]]$SlabDepth = 16,
  [Nullable[int]]$NativeThreadsPerWorker = $null,
  # Use LF4D_IMAGE to select a published image for installed ZEN macros.  The
  # released public image is the default; developers can override it locally.
  [string]$Image = $env:LF4D_IMAGE
)
$ErrorActionPreference='Stop'
if ([string]::IsNullOrWhiteSpace($Image)) { $Image = 'tertiarychimp/lf4d-alignment:0.1.0' }
$item=Get-Item -LiteralPath $InputCzi
if($item.Extension -ine '.czi'){throw 'Input must be a CZI.'}
$nvmeRoot=(Resolve-Path -LiteralPath $NvmeStageRoot).Path
$partition=Get-Partition -DriveLetter ([IO.Path]::GetPathRoot($nvmeRoot).TrimEnd(':','\'))
$disk=Get-Disk -Number $partition.DiskNumber
if($disk.BusType -ne 'NVMe'){throw "NvmeStageRoot must be on NVMe; found $($disk.BusType) ($($disk.FriendlyName))."}
$free=(Get-PSDrive -Name ([IO.Path]::GetPathRoot($nvmeRoot).TrimEnd(':','\'))).Free
if($free -lt ($item.Length * 2)){throw "NvmeStageRoot lacks capacity for source plus final staging. Free=$free bytes."}
$stamp=Get-Date -Format 'yyyyMMddHHmm'
$target=Join-Path $item.Directory.FullName ("{0}_output_{1}.czi" -f $item.BaseName,$stamp)
$qcTarget = [IO.Path]::ChangeExtension($target, '').TrimEnd('.') + '_ncc_qc.czi'
if(Test-Path -LiteralPath $qcTarget){throw "Refusing to overwrite existing output: $qcTarget"}
if(Test-Path -LiteralPath $target){throw "Refusing to overwrite existing output: $target"}
$id=[guid]::NewGuid().ToString('N'); $name="lf4d-parallel-fusion-$id"
$stage=Join-Path $nvmeRoot ".lf4d-parallel-fusion-$id"; New-Item -ItemType Directory -Path $stage | Out-Null
try {
  $viewer = Join-Path $PSScriptRoot 'Show-FusionProgress.ps1'
  Start-Process -FilePath 'powershell.exe' -ArgumentList @('-NoProfile', '-ExecutionPolicy', 'Bypass', '-File', $viewer, '-StageDirectory', $stage) | Out-Null
  $dockerArgs = @('create', '--name', $name, '--mount', "type=bind,src=$($item.Directory.FullName),dst=/input,readonly", '--mount', "type=bind,src=$stage,dst=/stage", $Image, 'fuse-czi-columns-parallel', "/input/$($item.Name)", '--registration-channel', $RegistrationChannel, '--output', '/stage', '--nvme-stage-root', '/stage', '--max-slab-depth', $SlabDepth, '--no-unstraightened-debug')
  if ($null -ne $Workers) { $dockerArgs += @('--max-workers', $Workers) }
  if ($null -ne $NativeThreadsPerWorker) { $dockerArgs += @('--native-threads-per-worker', $NativeThreadsPerWorker) }
  docker @dockerArgs | Out-Null
  docker start -a $name; if($LASTEXITCODE){throw 'Parallel fusion container failed.'}
  $manifestPath=Join-Path $stage 'tile_manifest.json'; if(!(Test-Path $manifestPath)){throw 'Tile manifest was not produced.'}
  $manifest=Get-Content $manifestPath -Raw | ConvertFrom-Json
  $manifest.tile_files=@($manifest.tile_files | ForEach-Object { Join-Path $stage ('tiles\' + [IO.Path]::GetFileName($_)) })
  if ($manifest.overlap_qc) {
    $stagedQc = Join-Path $stage ([IO.Path]::GetFileName($manifest.overlap_qc.path))
    if (!(Test-Path -LiteralPath $stagedQc -PathType Leaf)) { throw 'NCC QC volume was not produced.' }
    $manifest.overlap_qc.path = $qcTarget
  } else {
    Write-Warning 'The selected LF4D image does not generate the NCC QC volume.'
  }
  $stagedFinal=Join-Path $stage 'fused.czi'
  $manifest.output_czi=$stagedFinal; $manifest.result_json=($stagedFinal+'.json')
  $manifest | ConvertTo-Json -Depth 100 | Set-Content -LiteralPath $manifestPath -Encoding utf8
$projectRoot = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $projectRoot 'tools\run_zen_workspace_macro.py'
$macro = Join-Path $projectRoot 'zen_macros\AssembleFusedTilesZeroCopy.py'
  python $runner $macro --timeout 60 --tile-manifest $manifestPath
  if(!(Test-Path -LiteralPath $stagedFinal)){throw 'ZEN compositor did not produce final CZI in NVMe staging.'}
  $resultPath = $stagedFinal + '.json'; if(!(Test-Path -LiteralPath $resultPath)){throw 'ZEN compositor did not produce a validation result.'}
  $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
  if(@($result.verified_tile_starts_xy_px.PSObject.Properties).Count -ne @($manifest.columns).Count){throw 'ZEN compositor did not validate every final tile placement.'}
  Copy-Item -LiteralPath $stagedFinal -Destination $target
  if ($stagedQc) {
    [IO.File]::Copy($stagedQc, $qcTarget)
  }
  Copy-Item -LiteralPath $resultPath -Destination ($target+'.json')
  Write-Output $target
} finally { docker rm -f $name 2>$null | Out-Null }

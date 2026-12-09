param(
  [Parameter(Mandatory)][string]$InputCzi,
  [Parameter(Mandatory)][int]$RegistrationChannel,
  [Nullable[int]]$Workers = $null,
  [string]$NvmeStageRoot = 'C:\TempFusionFolder',
  [Nullable[int]]$SlabDepth = 16,
  [Nullable[int]]$NativeThreadsPerWorker = $null,
  [switch]$WriteUnfusedReview,
  [switch]$HideProgressWindow,
  [switch]$LaunchedFromZen,
  [switch]$OpenResultsInZen,
  [string]$OutputDirectory,
  # LF4D_IMAGE overrides the installed ZEN image preference and public default.
  [string]$Image = $env:LF4D_IMAGE
)
$ErrorActionPreference='Stop'
trap {
  if (!$LaunchedFromZen) { break }
  $message = $_.Exception.Message
  if ($launchLog) {
    Write-Host ("LF4D fusion failed: " + $message)
    $message += [Environment]::NewLine + [Environment]::NewLine + "Log: $launchLog"
  }
  Add-Type -AssemblyName System.Windows.Forms
  [void][Windows.Forms.MessageBox]::Show($message, 'LF4D Fusion Failed',
    [Windows.Forms.MessageBoxButtons]::OK, [Windows.Forms.MessageBoxIcon]::Error)
  exit 1
}
if ($LaunchedFromZen) {
  $logDirectory = Join-Path $env:LOCALAPPDATA 'LF4D/Logs'
  New-Item -ItemType Directory -Path $logDirectory -Force | Out-Null
  $launchLog = Join-Path $logDirectory ("fusion-{0}-{1}.log" -f (Get-Date -Format 'yyyyMMdd-HHmmss'), $PID)
  Start-Transcript -Path $launchLog | Out-Null
  Write-Host "Input: $InputCzi"

  $dockerPath = (Get-Command docker.exe -CommandType Application).Source
  $probe = [Diagnostics.ProcessStartInfo]::new($dockerPath)
  $probe.Arguments = 'version --format "{{.Server.Version}}"'
  $probe.CreateNoWindow = $true
  $probe.UseShellExecute = $false
  $probeProcess = [Diagnostics.Process]::Start($probe)
  try {
    if (!$probeProcess.WaitForExit(20000)) {
      $probeProcess.Kill()
      throw 'Docker Desktop did not respond within 20 seconds. Restart Docker Desktop and wait for its engine to start before retrying fusion.'
    }
    if ($probeProcess.ExitCode -ne 0) {
      throw 'Docker Desktop could not reach its engine. Start or restart Docker Desktop before retrying fusion.'
    }
  } finally { $probeProcess.Dispose() }
}
if ([string]::IsNullOrWhiteSpace($Image)) { $Image = 'tertiarychimp/lf4d-alignment:0.2.0' }
if ($WriteUnfusedReview -and $Image -eq 'tertiarychimp/lf4d-alignment:0.1.0') {
  throw "The selected Docker image ($Image) does not support the unfused review checkbox. Pull tertiarychimp/lf4d-alignment:0.2.0 and update LF4D_IMAGE."
}
Write-Host "Docker image: $Image"
$item=Get-Item -LiteralPath $InputCzi
if($item.Extension -ine '.czi'){throw 'Input must be a CZI.'}
$nvmeRoot=(Resolve-Path -LiteralPath $NvmeStageRoot).Path
$partition=Get-Partition -DriveLetter ([IO.Path]::GetPathRoot($nvmeRoot).TrimEnd(':','\'))
$disk=Get-Disk -Number $partition.DiskNumber
if($disk.BusType -ne 'NVMe'){throw "NvmeStageRoot must be on NVMe; found $($disk.BusType) ($($disk.FriendlyName))."}
$free=(Get-PSDrive -Name ([IO.Path]::GetPathRoot($nvmeRoot).TrimEnd(':','\'))).Free
if($free -lt ($item.Length * 2)){throw "NvmeStageRoot lacks capacity for source plus final staging. Free=$free bytes."}
$destination = $item.Directory.FullName
if ($OutputDirectory) {
  $directory = Get-Item -LiteralPath $OutputDirectory
  if ($directory -isnot [IO.DirectoryInfo]) { throw 'OutputDirectory must be an existing folder.' }
  $destination = $directory.FullName
}
$stamp=Get-Date -Format 'yyyyMMddHHmm'
$target=Join-Path $destination ("{0}_output_{1}.czi" -f $item.BaseName,$stamp)
$publishNccMap = !$LaunchedFromZen -and !$WriteUnfusedReview
$qcTarget = [IO.Path]::ChangeExtension($target, '').TrimEnd('.') + '_ncc_qc.czi'
if ($publishNccMap -and (Test-Path -LiteralPath $qcTarget)) { throw "Refusing to overwrite existing output: $qcTarget" }
if(Test-Path -LiteralPath ($target+'.json')){throw "Refusing to overwrite existing output: $target.json"}
if(Test-Path -LiteralPath $target){throw "Refusing to overwrite existing output: $target"}
$id=[guid]::NewGuid().ToString('N'); $name="lf4d-parallel-fusion-$id"
$stage=Join-Path $nvmeRoot ".lf4d-parallel-fusion-$id"; New-Item -ItemType Directory -Path $stage | Out-Null
$containerCreated = $false
try {
  if (!$HideProgressWindow) {
    $viewer = Join-Path $PSScriptRoot 'Show-FusionProgress.ps1'
    $viewerLaunch = [Diagnostics.ProcessStartInfo]::new('powershell.exe')
    $viewerLaunch.Arguments = '-NoProfile -STA -ExecutionPolicy Bypass -File "{0}" -StageDirectory "{1}"' -f $viewer, $stage
    $viewerLaunch.UseShellExecute = $false
    $viewerLaunch.CreateNoWindow = $true
    [Diagnostics.Process]::Start($viewerLaunch).Dispose()
  }
  $dockerArgs = @('create', '--name', $name, '--mount', "type=bind,src=$($item.Directory.FullName),dst=/input,readonly", '--mount', "type=bind,src=$stage,dst=/stage", $Image, 'fuse-czi-columns-parallel', "/input/$($item.Name)", '--registration-channel', $RegistrationChannel, '--output', '/stage', '--nvme-stage-root', '/stage', '--max-slab-depth', $SlabDepth, '--no-unstraightened-debug')
  if ($null -ne $Workers) { $dockerArgs += @('--max-workers', $Workers) }
  if ($null -ne $NativeThreadsPerWorker) { $dockerArgs += @('--native-threads-per-worker', $NativeThreadsPerWorker) }
  if ($WriteUnfusedReview) { $dockerArgs += '--write-unfused-review' }
  docker @dockerArgs | Out-Null
  if ($LASTEXITCODE) { throw 'Docker container creation failed.' }
  $containerCreated = $true
  docker start -a $name; if($LASTEXITCODE){throw 'Parallel fusion container failed.'}
  $manifestPath=Join-Path $stage 'tile_manifest.json'; if(!(Test-Path $manifestPath)){throw 'Tile manifest was not produced.'}
  $manifest=Get-Content $manifestPath -Raw | ConvertFrom-Json
  $manifest.tile_files=@($manifest.tile_files | ForEach-Object { Join-Path $stage ('tiles\' + [IO.Path]::GetFileName($_)) })
  $stagedQc = $null
  if (!$publishNccMap) {
    $manifest.PSObject.Properties.Remove('overlap_qc')
  } elseif ($manifest.overlap_qc) {
    $stagedQc = Join-Path $stage ([IO.Path]::GetFileName($manifest.overlap_qc.path))
    if (!(Test-Path -LiteralPath $stagedQc -PathType Leaf)) { throw 'NCC QC volume was not produced.' }
    $manifest.overlap_qc.path = $qcTarget
  } else {
    Write-Warning 'The selected LF4D image does not generate the NCC QC volume.'
  }
  $reviewCopies = @()
  if ($WriteUnfusedReview -and @($manifest.review_files | Where-Object { $_ }).Count -ne @($manifest.columns).Count) {
    throw 'Review export did not produce one CZI per column.'
  }
  foreach ($reviewFile in $manifest.review_files) {
    $fileName = [IO.Path]::GetFileName($reviewFile)
    $stagedReview = Join-Path (Join-Path $stage 'review') $fileName
    $reviewTarget = ([IO.Path]::ChangeExtension($target, '').TrimEnd('.')) + "_review_$fileName"
    if (!(Test-Path -LiteralPath $stagedReview -PathType Leaf)) { throw "Review CZI was not produced: $fileName" }
    if (Test-Path -LiteralPath $reviewTarget) { throw "Refusing to overwrite existing output: $reviewTarget" }
    $reviewCopies += @{source=$stagedReview; target=$reviewTarget}
  }
  if ($manifest.PSObject.Properties['review_files']) {
    $manifest.review_files = @($reviewCopies | ForEach-Object { $_.target })
    foreach ($column in $manifest.columns) {
      if ($column.review_file) { $column.review_file = $manifest.review_files[$column.tile] }
    }
  }
  $stagedFinal=Join-Path $stage 'fused.czi'
  $manifest.output_czi=$stagedFinal; $manifest.result_json=($stagedFinal+'.json')
  [IO.File]::WriteAllText($manifestPath, ($manifest | ConvertTo-Json -Depth 100), [Text.UTF8Encoding]::new($false))
$projectRoot = Split-Path -Parent $PSScriptRoot
$runner = Join-Path $projectRoot 'tools\run_zen_workspace_macro.py'
$macro = Join-Path $projectRoot 'zen_macros\AssembleFusedTilesZeroCopy.py'
  python $runner $macro --timeout 60 --tile-manifest $manifestPath
  if(!(Test-Path -LiteralPath $stagedFinal)){throw 'ZEN compositor did not produce final CZI in NVMe staging.'}
  $resultPath = $stagedFinal + '.json'; if(!(Test-Path -LiteralPath $resultPath)){throw 'ZEN compositor did not produce a validation result.'}
  $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
  if(@($result.verified_tile_starts_xy_px.PSObject.Properties).Count -ne @($manifest.columns).Count){throw 'ZEN compositor did not validate every final tile placement.'}
  [IO.File]::Copy($stagedFinal, $target)
  if ($stagedQc) {
    [IO.File]::Copy($stagedQc, $qcTarget)
  }
  foreach ($review in $reviewCopies) { [IO.File]::Copy($review.source, $review.target) }
  [IO.File]::Copy($resultPath, ($target+'.json'))
  if ($OpenResultsInZen) {
    $openRequest = Join-Path $stage 'open_results.json'
    $openLog = Join-Path $stage 'open_results.log'
    $files = @($target)
    $files += @($reviewCopies | ForEach-Object { $_.target })
    if ($stagedQc) { $files += $qcTarget }
    [IO.File]::WriteAllText($openRequest, (ConvertTo-Json -InputObject $files), [Text.UTF8Encoding]::new($false))
    try {
      python $runner (Join-Path $projectRoot 'zen_macros\OpenPublishedFusionResults.py') --timeout 120 --tile-manifest $openRequest --log $openLog
      if ($LASTEXITCODE -ne 0 -or !(Test-Path -LiteralPath $openLog) -or
          !(Select-String -LiteralPath $openLog -SimpleMatch '[ZEN-RUNNER] status: ok' -Quiet)) {
        throw "ZEN did not confirm opening the results. See $openLog"
      }
    } catch {
      $message = "Fusion files were saved to $destination. $($_.Exception.Message)"
      Write-Warning $message
      if ($LaunchedFromZen) {
        Add-Type -AssemblyName System.Windows.Forms
        [void][Windows.Forms.MessageBox]::Show($message, 'LF4D Fusion Results')
      }
    }
  }
  Write-Output $target
} finally {
  if ($containerCreated) { docker rm -f $name 2>$null | Out-Null }
}

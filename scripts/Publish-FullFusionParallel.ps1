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
if ([string]::IsNullOrWhiteSpace($Image)) { $Image = 'tertiarychimp/lf4d-alignment:0.2.1' }
if ($WriteUnfusedReview -and $Image -eq 'tertiarychimp/lf4d-alignment:0.1.0') {
  throw "The selected Docker image ($Image) does not support the unfused review checkbox. Pull tertiarychimp/lf4d-alignment:0.2.1 and update LF4D_IMAGE."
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
$control = Join-Path $env:LOCALAPPDATA "LF4D/Runs/$id"
[void](New-Item -ItemType Directory -Path $control -Force)
$decision = Join-Path $control 'decision'
$cancelGate = [Threading.Mutex]::new($false, "Local\LF4D-Fusion-$id")
$containerCreated = $false
$zenWriting = $false
$cancelled = $false
$pending = [Collections.Generic.List[object]]::new()

function Set-RunState($state, $detail = '') {
  @{ state = $state; detail = $detail } | ConvertTo-Json -Compress |
    Set-Content -LiteralPath (Join-Path $control 'state.json') -Encoding UTF8
}

function Test-Cancellation {
  (Test-Path -LiteralPath $decision) -and ([IO.File]::ReadAllText($decision) -eq 'cancel')
}

function Assert-NotCancelled {
  if (Test-Cancellation) { throw [OperationCanceledException]::new('Fusion cancelled.') }
}

function Start-DockerCommand($arguments) {
  $info = [Diagnostics.ProcessStartInfo]::new((Get-Command docker.exe -CommandType Application).Source, $arguments)
  $info.UseShellExecute = $false
  $info.CreateNoWindow = $true
  $info.RedirectStandardOutput = $true
  $info.RedirectStandardError = $true
  [Diagnostics.Process]::Start($info)
}

function Remove-RunContainer {
  if (!$script:containerCreated) { return }
  $remove = Start-DockerCommand "rm -f $name"
  try {
    $stdout = $remove.StandardOutput.ReadToEndAsync()
    $stderr = $remove.StandardError.ReadToEndAsync()
    if (!$remove.WaitForExit(15000)) {
      $remove.Kill()
      throw 'Docker did not confirm container removal.'
    }
    if ($remove.ExitCode -ne 0 -and $stderr.Result -notmatch 'No such container') {
      throw ("Docker could not remove the run container. " + $stderr.Result)
    }
    $script:containerCreated = $false
  } finally { $remove.Dispose() }
}

function Stage-OutputCopy($source, $destinationFile) {
  Assert-NotCancelled
  $partial = "$destinationFile.partial-$id"
  $inputStream = [IO.File]::OpenRead($source)
  try {
    $outputStream = [IO.File]::Open($partial, [IO.FileMode]::CreateNew, [IO.FileAccess]::Write)
    $pending.Add(@{ partial = $partial; final = $destinationFile })
    try {
      $buffer = New-Object byte[] (4MB)
      while (($read = $inputStream.Read($buffer, 0, $buffer.Length)) -gt 0) {
        Assert-NotCancelled
        $outputStream.Write($buffer, 0, $read)
      }
    } finally { $outputStream.Dispose() }
  } finally { $inputStream.Dispose() }
}

Set-RunState 'running'
Write-Host "Run control: $control"
try {
  if (!$HideProgressWindow) {
    $viewer = Join-Path $PSScriptRoot 'Show-FusionProgress.ps1'
    $viewerLaunch = [Diagnostics.ProcessStartInfo]::new('powershell.exe')
    $viewerLaunch.Arguments = '-NoProfile -STA -ExecutionPolicy Bypass -File "{0}" -StageDirectory "{1}" -ControlDirectory "{2}"' -f $viewer, $stage, $control
    $viewerLaunch.UseShellExecute = $false
    $viewerLaunch.CreateNoWindow = $true
    [Diagnostics.Process]::Start($viewerLaunch).Dispose()
  }
  $dockerArgs = @('create', '--name', $name, '--mount', "type=bind,src=$($item.Directory.FullName),dst=/input,readonly", '--mount', "type=bind,src=$stage,dst=/stage", $Image, 'fuse-czi-columns-parallel', "/input/$($item.Name)", '--registration-channel', $RegistrationChannel, '--output', '/stage', '--nvme-stage-root', '/stage', '--max-slab-depth', $SlabDepth, '--no-unstraightened-debug')
  if ($null -ne $Workers) { $dockerArgs += @('--max-workers', $Workers) }
  if ($null -ne $NativeThreadsPerWorker) { $dockerArgs += @('--native-threads-per-worker', $NativeThreadsPerWorker) }
  if ($WriteUnfusedReview) { $dockerArgs += '--write-unfused-review' }
  Assert-NotCancelled
  docker @dockerArgs | Out-Null
  if ($LASTEXITCODE) { throw 'Docker container creation failed.' }
  $containerCreated = $true
  Assert-NotCancelled
  docker start $name | Out-Null
  if ($LASTEXITCODE) { throw 'Parallel fusion container failed to start.' }
  $waiter = Start-DockerCommand "wait $name"
  try {
    while (!$waiter.WaitForExit(300)) { Assert-NotCancelled }
    Assert-NotCancelled
    $workerExit = $waiter.StandardOutput.ReadToEnd().Trim()
    if ($waiter.ExitCode -ne 0) { throw ('Could not wait for the fusion container. ' + $waiter.StandardError.ReadToEnd()) }
    docker logs $name
    if ($workerExit -ne '0') { throw "Parallel fusion container failed with exit code $workerExit." }
  } finally {
    if (!$waiter.HasExited) { $waiter.Kill() }
    $waiter.Dispose()
  }
  Assert-NotCancelled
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
  $assemblyLog = Join-Path $control 'assembly.log'
  $zenGate = [Threading.Mutex]::new($false, 'Local\LF4D-ZEN-Bridge')
  try {
    while (!$zenGate.WaitOne(300)) { Assert-NotCancelled }
    try {
      Assert-NotCancelled
      $zenWriting = $true
      python $runner $macro --timeout 60 --tile-manifest $manifestPath --log $assemblyLog
      if ((Test-Path -LiteralPath $assemblyLog) -and
          (Select-String -LiteralPath $assemblyLog -Pattern '^\[ZEN-RUNNER\] exit_code: ' -Quiet)) {
        $zenWriting = $false
      }
      Assert-NotCancelled
      if ($zenWriting) { throw "ZEN did not confirm that assembly ended. See $assemblyLog" }
    } finally { $zenGate.ReleaseMutex() }
  } finally { $zenGate.Dispose() }
  if(!(Test-Path -LiteralPath $stagedFinal)){throw 'ZEN compositor did not produce final CZI in NVMe staging.'}
  $resultPath = $stagedFinal + '.json'; if(!(Test-Path -LiteralPath $resultPath)){throw 'ZEN compositor did not produce a validation result.'}
  $result = Get-Content -LiteralPath $resultPath -Raw | ConvertFrom-Json
  if(@($result.verified_tile_starts_xy_px.PSObject.Properties).Count -ne @($manifest.columns).Count){throw 'ZEN compositor did not validate every final tile placement.'}
  Stage-OutputCopy $stagedFinal $target
  if ($stagedQc) { Stage-OutputCopy $stagedQc $qcTarget }
  foreach ($review in $reviewCopies) { Stage-OutputCopy $review.source $review.target }
  Stage-OutputCopy $resultPath ($target+'.json')
  [void]$cancelGate.WaitOne()
  try {
    Assert-NotCancelled
    [IO.File]::WriteAllText($decision, 'publish')
  } finally { $cancelGate.ReleaseMutex() }
  Set-RunState 'publishing'
  foreach ($copy in $pending) { [IO.File]::Move($copy.partial, $copy.final) }
  if ($OpenResultsInZen) {
    $openRequest = Join-Path $stage 'open_results.json'
    $openLog = Join-Path $stage 'open_results.log'
    $files = @($target)
    $files += @($reviewCopies | ForEach-Object { $_.target })
    if ($stagedQc) { $files += $qcTarget }
    [IO.File]::WriteAllText($openRequest, (ConvertTo-Json -InputObject $files), [Text.UTF8Encoding]::new($false))
    try {
      $openGate = [Threading.Mutex]::new($false, 'Local\LF4D-ZEN-Bridge')
      [void]$openGate.WaitOne()
      try {
        python $runner (Join-Path $projectRoot 'zen_macros\OpenPublishedFusionResults.py') --timeout 120 --tile-manifest $openRequest --log $openLog
      } finally { $openGate.ReleaseMutex(); $openGate.Dispose() }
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
  Set-RunState 'completed'
  Write-Output $target
} catch {
  if (Test-Cancellation) {
    $cancelled = $true
    Set-RunState 'cancelling'
  } else {
    Set-RunState 'failed' $_.Exception.Message
    throw
  }
} finally {
  $cleanupErrors = [Collections.Generic.List[string]]::new()
  try { Remove-RunContainer } catch { $cleanupErrors.Add($_.Exception.Message) }
  foreach ($copy in $pending) {
    try { [IO.File]::Delete($copy.partial) } catch { $cleanupErrors.Add($copy.partial + ': ' + $_.Exception.Message) }
  }
  if ($cancelled) {
    if ($zenWriting -or $containerCreated) {
      $cleanupErrors.Add("Staging may still be in use: $stage")
    } else {
      try {
        $resolved = (Resolve-Path -LiteralPath $stage).ProviderPath
        $expected = [IO.Path]::GetFullPath((Join-Path $nvmeRoot ".lf4d-parallel-fusion-$id"))
        $stageItem = Get-Item -LiteralPath $resolved -Force
        if ($resolved -ine $expected -or ($stageItem.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
          throw 'Staging path does not match the run directory.'
        }
        [IO.Directory]::Delete($resolved, $true)
      } catch { $cleanupErrors.Add($stage + ': ' + $_.Exception.Message) }
    }
    $detail = $cleanupErrors -join [Environment]::NewLine
    if ($detail) {
      Set-RunState 'cancel_incomplete' $detail
      Write-Warning ("Cancellation incomplete. " + $detail)
    } else {
      Set-RunState 'cancelled'
      Write-Host 'Fusion cancelled.'
    }
  } elseif ($cleanupErrors.Count) {
    Write-Warning ($cleanupErrors -join [Environment]::NewLine)
  }
  $cancelGate.Dispose()
}

if ($cancelled) {
  if ($cleanupErrors.Count) { exit 1 }
  exit 0
}

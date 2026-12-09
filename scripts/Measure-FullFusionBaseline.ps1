param(
  [Parameter(Mandatory)][string]$InputCzi,
  [Parameter(Mandatory)][string]$OutputDirectory,
  [int]$RegistrationChannel = 0,
  [string]$Image = 'lf4d-alignment:dev',
  [int]$SampleSeconds = 1
)

$ErrorActionPreference = 'Stop'
$inputItem = Get-Item -LiteralPath $InputCzi
if ($inputItem.Extension -ine '.czi') { throw 'InputCzi must be a CZI file.' }
if (Test-Path -LiteralPath $OutputDirectory) { throw "Refusing to reuse existing output directory: $OutputDirectory" }
if ($SampleSeconds -lt 1) { throw 'SampleSeconds must be positive.' }

New-Item -ItemType Directory -Path $OutputDirectory | Out-Null
$telemetryPath = Join-Path $OutputDirectory 'telemetry.jsonl'
$stdoutPath = Join-Path $OutputDirectory 'container.stdout.log'
$stderrPath = Join-Path $OutputDirectory 'container.stderr.log'
$containerName = 'lf4d-c4-baseline-' + [guid]::NewGuid().ToString('N')
$dockerArgs = @(
  'run', '--name', $containerName,
  '--mount', "type=bind,src=$($inputItem.Directory.FullName),dst=/input,readonly",
  '--mount', "type=bind,src=$OutputDirectory,dst=/output",
  $Image, 'fuse-czi-columns', "/input/$($inputItem.Name)",
  '--registration-channel', $RegistrationChannel, '--output', '/output'
)

$metadata = [ordered]@{
  kind = 'lf4d-full-fusion-baseline'; started_utc = [DateTime]::UtcNow.ToString('o')
  input = $inputItem.FullName; input_bytes = $inputItem.Length; image = $Image
  registration_channel = $RegistrationChannel; command = @('docker') + $dockerArgs
  gpu = (& nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv,noheader 2>$null)
}
$metadata | ConvertTo-Json -Depth 10 | Set-Content -LiteralPath (Join-Path $OutputDirectory 'benchmark-metadata.json') -Encoding utf8

$stopwatch = [Diagnostics.Stopwatch]::StartNew()
$dockerArgumentLine = ($dockerArgs | ForEach-Object {
  if ($_ -match '[\s"]') { '"' + ($_ -replace '"', '\"') + '"' } else { $_ }
}) -join ' '
$process = Start-Process -FilePath docker -ArgumentList $dockerArgumentLine -NoNewWindow -PassThru `
  -RedirectStandardOutput $stdoutPath -RedirectStandardError $stderrPath
try {
  while (-not $process.HasExited) {
    $gpu = & nvidia-smi --query-gpu=timestamp,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw,pcie.link.gen.current,pcie.link.width.current --format=csv,noheader,nounits 2>$null
    $dockerProcess = Get-Process -Name 'com.docker.backend','vmmemWSL','docker' -ErrorAction SilentlyContinue |
      Measure-Object -Property CPU -Sum
    $disk = Get-CimInstance Win32_PerfFormattedData_PerfDisk_LogicalDisk -Filter "Name='$($inputItem.PSDrive.Name):'" -ErrorAction SilentlyContinue
    [ordered]@{
      elapsed_seconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 3)
      utc = [DateTime]::UtcNow.ToString('o'); gpu = $gpu
      docker_cpu_seconds = if ($dockerProcess.Count) { $dockerProcess.Sum } else { $null }
      disk_read_bytes_per_sec = $disk.DiskReadBytesPersec; disk_write_bytes_per_sec = $disk.DiskWriteBytesPersec
      disk_percent_idle = $disk.PercentIdleTime
    } | ConvertTo-Json -Compress | Add-Content -LiteralPath $telemetryPath -Encoding utf8
    Start-Sleep -Seconds $SampleSeconds
    $process.Refresh()
  }
  $process.WaitForExit()
  $exitCode = $process.ExitCode
  if ($exitCode -ne 0) { throw "Fusion container exited with code $exitCode. See $stderrPath" }
  $jobPath = Join-Path $OutputDirectory 'job.json'
  if (-not (Test-Path -LiteralPath $jobPath)) { throw 'Fusion container did not produce job.json.' }
  $job = Get-Content -LiteralPath $jobPath -Raw | ConvertFrom-Json
  [ordered]@{
    wall_seconds = [math]::Round($stopwatch.Elapsed.TotalSeconds, 3)
    workflow_seconds = $job.seconds; output_czi = $job.output_czi
    output_bytes = (Get-Item -LiteralPath (Join-Path $OutputDirectory $job.output_czi)).Length
    tile_count = @($job.tiles).Count
  } | ConvertTo-Json | Set-Content -LiteralPath (Join-Path $OutputDirectory 'benchmark-summary.json') -Encoding utf8
} finally {
  $stopwatch.Stop()
  docker rm -f $containerName 2>$null | Out-Null
}

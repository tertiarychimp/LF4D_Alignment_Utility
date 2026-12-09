param(
  [Parameter(Mandatory)][string]$StageDirectory,
  [Parameter(Mandatory)][string]$OutputCzi,
  [Parameter(Mandatory)][string]$CpuManifest,
  [Parameter(Mandatory)][string]$CpuZenJson
)

$ErrorActionPreference = 'Stop'
$stage = (Resolve-Path -LiteralPath $StageDirectory).Path
$log = Join-Path $stage 'postprocess.log'
try {
  $manifest = Join-Path $stage 'tile_manifest.json'
  while (!(Test-Path -LiteralPath $manifest)) { Start-Sleep -Seconds 20 }
  & "$PSScriptRoot\Publish-GpuFullFusion.ps1" -StageDirectory $stage -OutputCzi $OutputCzi 2>&1 | Tee-Object -FilePath $log -Append
  $gpuZen = $OutputCzi + '.json'
  $report = Join-Path $stage 'cpu_parallel_vs_gpu_full.json'
  python "$PSScriptRoot\summarize_gpu_full_benchmark.py" --cpu-manifest $CpuManifest --cpu-zen $CpuZenJson --gpu-manifest $manifest --gpu-zen $gpuZen --output $report 2>&1 | Tee-Object -FilePath $log -Append
} catch {
  $_ | Out-String | Tee-Object -FilePath $log -Append
  exit 1
}

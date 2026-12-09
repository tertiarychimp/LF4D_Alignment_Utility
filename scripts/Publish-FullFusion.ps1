param(
  [Parameter(Mandatory)][string]$InputCzi,
  [Parameter(Mandatory)][int]$RegistrationChannel,
  [Nullable[int]]$Workers = $null,
  [string]$Image = 'lf4d-alignment:dev'
)

# Compatibility entry point. Full fusion is now always the adaptive parallel workflow.
$arguments = @('-InputCzi', $InputCzi, '-RegistrationChannel', $RegistrationChannel, '-Image', $Image)
if ($null -ne $Workers) { $arguments += @('-Workers', $Workers) }
& (Join-Path $PSScriptRoot 'Publish-FullFusionParallel.ps1') @arguments
exit $LASTEXITCODE

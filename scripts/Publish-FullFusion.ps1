param(
  [Parameter(Mandatory)][string]$InputCzi,
  [Parameter(Mandatory)][int]$RegistrationChannel,
  [Nullable[int]]$Workers = $null,
  [switch]$WriteUnfusedReview,
  [switch]$HideProgressWindow,
  [string]$OutputDirectory,
  [string]$Image = $env:LF4D_IMAGE
)

# Compatibility entry point. Full fusion is now always the adaptive parallel workflow.
$arguments = @('-InputCzi', $InputCzi, '-RegistrationChannel', $RegistrationChannel)
if ($Image) { $arguments += @('-Image', $Image) }
if ($OutputDirectory) { $arguments += @('-OutputDirectory', $OutputDirectory) }
if ($WriteUnfusedReview) { $arguments += '-WriteUnfusedReview' }
if ($HideProgressWindow) { $arguments += '-HideProgressWindow' }
if ($null -ne $Workers) { $arguments += @('-Workers', $Workers) }
& (Join-Path $PSScriptRoot 'Publish-FullFusionParallel.ps1') @arguments
exit $LASTEXITCODE

param(
  [Parameter(Mandatory)][ValidatePattern('^[^\s]+/[^\s]+:[^\s]+$')][string]$Image
)

$ErrorActionPreference = 'Stop'
$projectRoot = Split-Path -Parent $PSScriptRoot

docker version --format '{{.Server.Version}}' | Out-Null
if ($LASTEXITCODE) { throw 'Docker Desktop is not running or its Linux engine is unavailable.' }

Push-Location $projectRoot
try {
  docker build --pull --tag $Image .
  if ($LASTEXITCODE) { throw 'Docker build failed.' }
  docker push $Image
  if ($LASTEXITCODE) { throw 'Docker push failed. Run docker login for the selected registry.' }
  docker pull $Image
  if ($LASTEXITCODE) { throw 'Post-push pull verification failed.' }
  docker run --rm --entrypoint python $Image -c "import lf4d_alignment; print('LF4D image verification passed')"
  if ($LASTEXITCODE) { throw 'Published image import verification failed.' }
} finally {
  Pop-Location
}

Write-Output "Published and verified: $Image"

[CmdletBinding()]
param(
    [Parameter(Mandatory)]
    [ValidateScript({ Test-Path -LiteralPath $_ -PathType Leaf })]
    [string]$InputCzi,
    [string]$Image = "lf4d-alignment:dev",
    [int]$ReferenceScene = 0,
    [int]$MovingScene = 1,
    [switch]$WriteIntermediate
)

$ErrorActionPreference = "Stop"
$inputItem = Get-Item -LiteralPath $InputCzi
if ($inputItem.Extension -ine ".czi") { throw "InputCzi must name a .czi file." }
if ($ReferenceScene -eq $MovingScene) { throw "ReferenceScene and MovingScene must differ." }

$inputDirectory = $inputItem.Directory.FullName
$inputName = $inputItem.Name
$stem = [System.IO.Path]::GetFileNameWithoutExtension($inputName)
$finalCzi = Join-Path $inputDirectory "${stem}_processed.czi"
$finalManifest = Join-Path $inputDirectory "${stem}_processed.json"
$finalArtifacts = Join-Path $inputDirectory "${stem}_processed_artifacts"
if (Test-Path -LiteralPath $finalCzi) { throw "Refusing to overwrite existing output: $finalCzi" }
if (Test-Path -LiteralPath $finalManifest) { throw "Refusing to overwrite existing manifest: $finalManifest" }

$stagingRoot = Join-Path $inputDirectory ".lf4d-alignment-staging"
$jobId = [guid]::NewGuid().ToString("N")
$stage = Join-Path $stagingRoot $jobId
$containerName = "lf4d-alignment-$jobId"
New-Item -ItemType Directory -Force -Path $stage | Out-Null

try {
    $publisherStarted = [System.Diagnostics.Stopwatch]::StartNew()
    $arguments = @(
        "create", "--name", $containerName,
        "--mount", "type=bind,src=$inputDirectory,dst=/input,readonly",
        $Image, "register-scenes", "/input/$inputName", "--output", "/work/job",
        "--reference-scene", $ReferenceScene, "--moving-scene", $MovingScene
    )
    if ($WriteIntermediate) { $arguments += "--write-intermediate" }
    & docker @arguments | Out-Null
    if ($LASTEXITCODE -ne 0) { throw "Docker could not create the alignment container." }

    & docker start -a $containerName
    if ($LASTEXITCODE -ne 0) { throw "Alignment container failed; retained as $containerName for diagnostics." }

    $copyStarted = [System.Diagnostics.Stopwatch]::StartNew()
    & docker cp "${containerName}:/work/job/." $stage
    $copyStarted.Stop()
    if ($LASTEXITCODE -ne 0) { throw "Could not bulk-copy completed job artifacts from $containerName." }

    $jobManifestPath = Join-Path $stage "job.json"
    $jobManifest = Get-Content -LiteralPath $jobManifestPath -Raw | ConvertFrom-Json
    $export = $jobManifest.czi_export
    if ($null -eq $export) { throw "Job manifest is missing czi_export integrity metadata." }
    $stagedCzi = Join-Path $stage $export.file
    if (-not (Test-Path -LiteralPath $stagedCzi -PathType Leaf)) { throw "Published CZI is missing from staging." }
    if ((Get-Item -LiteralPath $stagedCzi).Length -ne [int64]$export.bytes) { throw "Published CZI size does not match job manifest." }
    if ((Get-FileHash -LiteralPath $stagedCzi -Algorithm SHA256).Hash.ToLowerInvariant() -ne $export.sha256) {
        throw "Published CZI checksum does not match job manifest."
    }

    $validationStarted = [System.Diagnostics.Stopwatch]::StartNew()
    $inspectionJson = & docker run --rm --mount "type=bind,src=$stage,dst=/verify,readonly" $Image inspect "/verify/$($export.file)"
    if ($LASTEXITCODE -ne 0) { throw "CZI validation reader could not open the staged file." }
    $inspection = $inspectionJson | ConvertFrom-Json
    $volume = $inspection[0]
    $dimensions = @{}
    for ($index = 0; $index -lt $volume.axes.Count; $index += 1) {
        $dimensions[$volume.axes[$index]] = $volume.shape[$index]
    }
    $actualShape = @($dimensions["Z"], $dimensions["Y"], $dimensions["X"])
    if ((@($actualShape) -join ",") -ne (@($export.shape_zyx) -join ",")) {
        throw "Published CZI dimensions do not match the completed job."
    }
    $validationStarted.Stop()

    # File moves within this NTFS directory are atomic. Publish the completion marker last.
    Move-Item -LiteralPath $stagedCzi -Destination $finalCzi
    $sidecars = Get-ChildItem -LiteralPath $stage -Force | Where-Object { $_.Name -notin @($export.file, "job.json") }
    if ($sidecars) {
        $sidecarStage = Join-Path $stage "artifacts"
        New-Item -ItemType Directory -Force -Path $sidecarStage | Out-Null
        $sidecars | Move-Item -Destination $sidecarStage
        Move-Item -LiteralPath $sidecarStage -Destination $finalArtifacts
    }
    $publisherStarted.Stop()
    $jobManifest | Add-Member -Force -NotePropertyName czi_publication -NotePropertyValue ([ordered]@{
        bulk_copy_seconds = $copyStarted.Elapsed.TotalSeconds
        validation_seconds = $validationStarted.Elapsed.TotalSeconds
        total_seconds = $publisherStarted.Elapsed.TotalSeconds
        published_czi = [System.IO.Path]::GetFileName($finalCzi)
    })
    $jobManifest | ConvertTo-Json -Depth 16 | Set-Content -LiteralPath $jobManifestPath -Encoding utf8
    Move-Item -LiteralPath $jobManifestPath -Destination $finalManifest
    Remove-Item -LiteralPath $stage -Force -Recurse
    & docker rm $containerName | Out-Null
    Write-Output $finalCzi
}
catch {
    Write-Error $_
    Write-Error "Staging retained at $stage. Container retained as $containerName when created."
    exit 1
}

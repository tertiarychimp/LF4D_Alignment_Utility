LF4D Fusion for ZEN
===================

Contents
--------
LF4D_FullFusion.py  ZEN CZMAC launcher for the LF4D full-fusion workflow.

Prerequisites
-------------
* Windows workstation with ZEN and its TCP Macro bridge configured for the LF4D project.
* Docker Desktop running in Linux-container mode, for CPU fusion.
* A local LF4D project installation containing scripts\Publish-FullFusionParallel.ps1,
  tools\run_zen_workspace_macro.py, zen_macros\AssembleFusedTilesZeroCopy.py, and the
  configured ZEN TCP macro runner.
* A fast NVMe staging directory, normally C:\TempFusionFolder, with at least twice the
  input CZI size free. The workflow rejects non-NVMe locations.

Container installation
----------------------
From PowerShell, install the public LF4D release image:

    docker pull tertiarychimp/lf4d-alignment:0.2.1

The macro uses tertiarychimp/lf4d-alignment:0.2.1 by default. To select a later
compatible release explicitly, set LF4D_IMAGE before starting ZEN:

    [Environment]::SetEnvironmentVariable('LF4D_IMAGE', 'tertiarychimp/lf4d-alignment:0.2.1', 'User')

Close and reopen ZEN after setting LF4D_IMAGE.

Macro installation
------------------
1. Extract this ZIP to a local folder.
2. In LF4D_FullFusion.py, change PROJECT_ROOT to the full path of the installed LF4D
   project directory. Keep the r prefix on the Windows path.
3. In ZEN, open the Macro editor/organizer and import LF4D_FullFusion.py as a CZMAC
   macro. Save it with the name "LF4D Fusion Utility".
4. Confirm the project-local TCP macro wrapper is installed and reachable on
   127.0.0.1:52757 as CodexRunWorkspaceMacro_LF4DLocal. This is required because the
   launcher asks ZEN to assemble the final M-tile CZI without an additional voxel copy.

Running the workflow
--------------------
1. Open and save the input CZI in ZEN. The active document must be a saved .czi file.
2. Run "LF4D Fusion Utility". The progress window opens automatically. The output folder defaults to the last folder used. Enable "Open Fusion results when completed" to open the fused CZI and any unfused review CZIs in ZEN. Select the registration channel, output folder, and
   worker limit. The optional quality-control review uses only intensities from
   the selected registration channel, with one red or green display channel per
   source stack. ZEN uses the public 0.2.1 image by default. Set LF4D_IMAGE to override the image.
3. The macro starts the background fusion job and returns control to ZEN.
   Each completed Z-column shows its lowest, median, and highest final seam NCC.
   Green is above 50%; yellow is 20% through 50%; red is below 20%. Hover over a
   cell for its decimal score and the color meaning. Use "Cancel fusion" to
   stop the displayed run and remove its temporary working files. Closing the
   progress window leaves fusion running.
4. The result is written to the selected output folder as
   <input-stem>_output_YYYYMMDDHHMM.czi, with a companion .czi.json validation record.

Behavior and safeguards
-----------------------
* Input scenes are grouped by metadata XY position (50-pixel tolerance), ordered by Z,
  and fused into M tiles.
* Registration is calculated only for the selected channel; the accepted composite
  transform is applied identically to all available channels.
* Existing output names are never overwritten.
* The final CZI is verified for all expected tile positions before publication.

Troubleshooting
---------------
* "docker" errors: start Docker Desktop and verify `docker run --rm hello-world`.
* Image-not-found errors: check LF4D_IMAGE and run docker pull with the same reference.
* TCP macro errors: verify ZEN's TCP Macro service, port 52757, and macro name above.
* NVMe errors: provide a valid NVMe path with sufficient free capacity.

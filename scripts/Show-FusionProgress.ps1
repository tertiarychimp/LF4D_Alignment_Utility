param(
  [Parameter(Mandatory)][string]$StageDirectory,
  [string]$ControlDirectory
)

# This viewer is deliberately a separate process: closing it cannot affect Docker or ZEN assembly.
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
Add-Type -TypeDefinition @"
using System;
using System.IO.Pipes;
using System.Text;
using System.Threading.Tasks;

public static class FusionDockerHealth
{
    public static Task<bool> Probe()
    {
        return Task.Run(() =>
        {
            try
            {
                using (var pipe = new NamedPipeClientStream(".", "dockerDesktopLinuxEngine",
                    PipeDirection.InOut, PipeOptions.Asynchronous))
                {
                    pipe.Connect(500);
                    byte[] request = Encoding.ASCII.GetBytes(
                        "GET /_ping HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
                    if (!pipe.WriteAsync(request, 0, request.Length).Wait(500)) return false;
                    var status = new StringBuilder();
                    var buffer = new byte[128];
                    var deadline = System.Diagnostics.Stopwatch.StartNew();
                    while (status.Length < 256)
                    {
                        int remaining = 1000 - (int)deadline.ElapsedMilliseconds;
                        if (remaining <= 0) return false;
                        var read = pipe.ReadAsync(buffer, 0, buffer.Length);
                        if (!read.Wait(remaining) || read.Result == 0) return false;
                        status.Append(Encoding.ASCII.GetString(buffer, 0, read.Result));
                        string response = status.ToString();
                        int lineEnd = response.IndexOf('\n');
                        if (lineEnd >= 0)
                            return response.StartsWith("HTTP/1.1 200 ", StringComparison.Ordinal)
                                || response.StartsWith("HTTP/1.0 200 ", StringComparison.Ordinal);
                    }
                }
            }
            catch { }
            return false;
        });
    }
}
"@
$form = New-Object System.Windows.Forms.Form
$form.Text = 'LF4D Fusion Progress'; $form.Width = 1000; $form.Height = 620
$form.StartPosition = 'CenterScreen'
$summary = New-Object System.Windows.Forms.Label
$header = New-Object System.Windows.Forms.Panel
$header.Dock = 'Top'; $header.Height = 62
$summary.Dock = 'Fill'; $summary.Padding = [System.Windows.Forms.Padding]::new(10, 8, 0, 0)
$health = New-Object System.Windows.Forms.Label
$health.Dock = 'Right'; $health.Width = 175
$health.Padding = [System.Windows.Forms.Padding]::new(8, 8, 0, 0)
$health.Text = 'Docker Health: checking'
$healthLight = New-Object System.Windows.Forms.Panel
$healthLight.Size = [System.Drawing.Size]::new(10, 10)
$healthLight.Location = [System.Drawing.Point]::new(151, 11)
$healthLight.BackColor = [System.Drawing.Color]::Gray
$health.Controls.Add($healthLight)
$cancelButton = New-Object System.Windows.Forms.Button
$cancelButton.Text = 'Cancel fusion'
$cancelButton.Size = [System.Drawing.Size]::new(144, 25)
$cancelButton.Location = [System.Drawing.Point]::new(8, 30)
$cancelButton.Visible = [bool]$ControlDirectory
$health.Controls.Add($cancelButton)
$stateTooltip = New-Object System.Windows.Forms.ToolTip
$header.Controls.Add($summary)
$header.Controls.Add($health)
$form.Controls.Add($header)
$rows = New-Object System.Windows.Forms.DataGridView
$rows.Dock = 'Fill'; $rows.ReadOnly = $true; $rows.RowHeadersVisible = $false
$rows.AllowUserToAddRows = $false; $rows.AllowUserToDeleteRows = $false
$rows.MultiSelect = $false; $rows.ShowCellToolTips = $true; $rows.BackgroundColor = [System.Drawing.Color]::White
$rows.AutoSizeColumnsMode = 'Fill'
foreach ($column in @(
    @{Key='Tile'; Heading='Z-column'; Width=75},
    @{Key='Status'; Heading='Status'; Width=85},
    @{Key='Threads'; Heading='Worker threads'; Width=95},
    @{Key='Duration'; Heading='Total time'; Width=90},
    @{Key='Stage'; Heading='Stage'; Width=260},
    @{Key='Low'; Heading='NCC low'; Width=90},
    @{Key='Median'; Heading='NCC median'; Width=95},
    @{Key='High'; Heading='NCC high'; Width=90}
)) {
  $index = $rows.Columns.Add($column.Key, $column.Heading)
  $rows.Columns[$index].FillWeight = $column.Width
  $rows.Columns[$index].SortMode = 'NotSortable'
}
$form.Controls.Add($rows)
$monitor = New-Object System.Windows.Forms.Label
$monitor.Dock = 'Bottom'; $monitor.Height = 105; $monitor.Padding = [System.Windows.Forms.Padding]::new(10, 8, 0, 0)
$monitor.BorderStyle = 'FixedSingle'; $monitor.Font = New-Object System.Drawing.Font('Consolas', 10)
$form.Controls.Add($monitor)
# Dock the header and footer before the grid fills the remaining space.
$rows.BringToFront()

function Format-Duration($start, $finish) {
  if ($null -eq $start -or $null -eq $finish) { return '-' }
  $elapsed = [TimeSpan]::FromSeconds([Math]::Max(0, [double]$finish - [double]$start))
  return '{0:00}:{1:00}:{2:00}' -f [Math]::Floor($elapsed.TotalHours), $elapsed.Minutes, $elapsed.Seconds
}

function Update-DockerHealth {
  if ($null -ne $script:healthProbe) {
    if (!$script:healthProbe.IsCompleted) { return }
    if ($script:healthProbe.Result) {
      $health.Text = 'Docker Health: reachable'
      $healthLight.BackColor = [System.Drawing.Color]::ForestGreen
    } else {
      $health.Text = 'Docker Health: unavailable'
      $healthLight.BackColor = [System.Drawing.Color]::Firebrick
    }
  }
  $script:healthProbe = [FusionDockerHealth]::Probe()
}

function Update-Resources {
  try {
    $cpu = (Get-CimInstance Win32_Processor | Measure-Object -Property LoadPercentage -Average).Average
    $os = Get-CimInstance Win32_OperatingSystem
    $memoryTotal = [double]$os.TotalVisibleMemorySize * 1KB; $memoryFree = [double]$os.FreePhysicalMemory * 1KB
    $memoryPct = if ($memoryTotal) { 100 * (1 - $memoryFree / $memoryTotal) } else { 0 }
    $disk = Get-Counter '\PhysicalDisk(_Total)\% Disk Time','\PhysicalDisk(_Total)\Disk Read Bytes/sec','\PhysicalDisk(_Total)\Disk Write Bytes/sec' -ErrorAction Stop
    $values = @{}; $disk.CounterSamples | ForEach-Object { $values[$_.Path.Split('\')[-1]] = $_.CookedValue }
    $gpu = 'Unavailable'
    $nvidia = Get-Command nvidia-smi.exe -ErrorAction SilentlyContinue
    if ($nvidia) { $gpu = (& $nvidia.Source --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>$null | Select-Object -First 1) }
    $monitor.Text = "Resource monitor (total host activity)`r`nCPU     {0,5:N1}%`r`nMemory  {1,5:N1}%  ({2:N1} / {3:N1} GB)`r`nDisk    {4,5:N1}%  read {5:N0} MB/s  write {6:N0} MB/s`r`nGPU     {7}" -f $cpu,$memoryPct,(($memoryTotal-$memoryFree)/1GB),($memoryTotal/1GB),$values['% Disk Time'],($values['Disk Read Bytes/sec']/1MB),($values['Disk Write Bytes/sec']/1MB),$gpu
  } catch { $monitor.Text = 'Resource monitor unavailable: ' + $_.Exception.Message }
}
function Show-Ncc($row, $scores) {
  $valid = @($scores | Where-Object {
    $null -ne $_ -and $_ -is [ValueType] -and
      ![double]::IsNaN([double]$_) -and ![double]::IsInfinity([double]$_)
  } | Sort-Object)
  if (!$valid.Count) {
    foreach ($column in 'Low', 'Median', 'High') {
      $row.Cells[$column].Value = 'N/A'
      $row.Cells[$column].ToolTipText = 'No valid final preblend seam NCC is available.'
    }
    return
  }
  $median = ($valid[[int][Math]::Floor(($valid.Count - 1) / 2)] +
             $valid[[int][Math]::Floor($valid.Count / 2)]) / 2.0
  $values = @{Low=$valid[0]; Median=$median; High=$valid[-1]}
  $labels = @{Low='Lowest'; Median='Median'; High='Highest'}
  foreach ($column in 'Low', 'Median', 'High') {
    $score = $values[$column]
    if ($score -gt 0.50) {
      $light = 'PaleGreen'; $meaning = 'Green indicates NCC above 0.50.'
    } elseif ($score -ge 0.20) {
      $light = 'Khaki'; $meaning = 'Yellow indicates NCC from 0.20 through 0.50.'
    } else {
      $light = 'LightCoral'; $meaning = 'Red indicates NCC below 0.20.'
    }
    $cell = $row.Cells[$column]
    $cell.Value = $score.ToString('P1')
    $displayScore = ([double]$score).ToString('0.####', [Globalization.CultureInfo]::InvariantCulture)
    $cell.ToolTipText = "{0} NCC: {1}`r`n{2}" -f $labels[$column], $displayScore, $meaning
    $cell.Style.BackColor = [System.Drawing.Color]::FromName($light)
    $cell.Style.SelectionBackColor = $cell.Style.BackColor
    $cell.Style.SelectionForeColor = [System.Drawing.Color]::Black
  }
}

if ($ControlDirectory) {
  $decision = Join-Path $ControlDirectory 'decision'
  $statePath = Join-Path $ControlDirectory 'state.json'
  $id = Split-Path -Leaf $ControlDirectory
  $cancelGate = [Threading.Mutex]::new($false, "Local\LF4D-Fusion-$id")
  $cancelButton.Add_Click({
    $choice = [Windows.Forms.MessageBox]::Show($form,
      'Cancel this fusion run and remove its temporary working files?',
      'Cancel fusion', [Windows.Forms.MessageBoxButtons]::YesNo,
      [Windows.Forms.MessageBoxIcon]::Question, [Windows.Forms.MessageBoxDefaultButton]::Button2)
    if ($choice -ne [Windows.Forms.DialogResult]::Yes) { return }
    try {
      [void]$cancelGate.WaitOne()
      try {
        $current = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json
        if ($current.state -eq 'running' -and !(Test-Path -LiteralPath $decision)) {
          [IO.File]::WriteAllText($decision, 'cancel')
        }
      } finally { $cancelGate.ReleaseMutex() }
      $cancelButton.Enabled = $false
    } catch {
      [void][Windows.Forms.MessageBox]::Show($form, $_.Exception.Message, 'Could not cancel fusion')
    }
  })
}

function Update-RunState {
  if (!$ControlDirectory) { return }
  try { $current = Get-Content -LiteralPath $statePath -Raw | ConvertFrom-Json } catch { return }
  $cancelButton.Enabled = $current.state -eq 'running' -and !(Test-Path -LiteralPath $decision)
  if ($current.state -eq 'running' -and (Test-Path -LiteralPath $decision)) {
    try { if ([IO.File]::ReadAllText($decision) -eq 'cancel') { $summary.Text = 'Cancelling fusion...' } } catch {}
  } elseif ($current.state -eq 'cancelling') {
    $summary.Text = 'Cancelling fusion and removing temporary files...'
  } elseif ($current.state -eq 'cancelled') {
    $summary.Text = 'Cancelled. Temporary working files removed.'
  } elseif ($current.state -eq 'cancel_incomplete') {
    $stateTooltip.SetToolTip($summary, [string]$current.detail)
    $summary.Text = "Cancellation incomplete:`r`n$($current.detail)"
  } elseif ($current.state -eq 'publishing') {
    $summary.Text = 'Publishing completed fusion results...'
  } elseif ($current.state -eq 'failed') {
    $summary.Text = "Fusion failed: $($current.detail)"
  }
}

function Update-Progress {
  $overviewPath = Join-Path $StageDirectory 'progress\overview.json'
  if (!(Test-Path -LiteralPath $overviewPath)) { $summary.Text = 'Preparing adaptive fusion...'; return }
  try { $overview = Get-Content -LiteralPath $overviewPath -Raw | ConvertFrom-Json } catch { return }
  $a = $overview.resource_allocation
  $summary.Text = "Status: $($overview.status)   Workers: $($a.worker_count) x $($a.threads_per_worker) threads   CPU budget: $($a.cpu_budget)/$($a.logical_cpus)   RAM budget: {0:N1} GB`r`nTotal time: $(Format-Duration $overview.job_started_at_epoch $overview.job_finished_at_epoch)" -f ($a.memory_budget_bytes / 1GB)
  $records = @(Get-ChildItem -LiteralPath (Join-Path $StageDirectory 'progress') -Filter 'column_*.json' -ErrorAction SilentlyContinue | ForEach-Object {
    try { $record = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json } catch { return }
    $record
  } | Sort-Object column_id)
  $manifestPath = Join-Path $StageDirectory 'tile_manifest.json'
  if (!$script:manifestColumns -and (Test-Path -LiteralPath $manifestPath) -and
      @($records | Where-Object { $_.status -eq 'completed' -and !$_.PSObject.Properties['final_preblend_ncc'] }).Count) {
    try { $script:manifestColumns = (Get-Content -LiteralPath $manifestPath -Raw | ConvertFrom-Json).columns } catch {}
  }
  $snapshot = ConvertTo-Json -InputObject @($records, [bool]$script:manifestColumns) -Depth 10 -Compress
  if ($snapshot -eq $script:progressSnapshot) { return }
  $script:progressSnapshot = $snapshot
  $firstRow = $rows.FirstDisplayedScrollingRowIndex
  $rows.SuspendLayout()
  try {
    $rows.Rows.Clear()
    foreach ($record in $records) {
      $threads = if ($record.thread_count) { $record.thread_count } else { 'waiting' }
      $duration = Format-Duration $record.column_started_at_epoch $record.column_finished_at_epoch
      $index = $rows.Rows.Add(@([string]$record.column_id, $record.status, $threads, $duration, $record.stage))
      if ($record.status -eq 'completed') {
        $scores = $record.final_preblend_ncc
        if (!$record.PSObject.Properties['final_preblend_ncc']) {
          $column = $script:manifestColumns | Where-Object { $_.tile -eq $record.column_id }
          $scores = $column.pairs | ForEach-Object { $_.final_preblend_ncc }
        }
        Show-Ncc $rows.Rows[$index] $scores
      }
    }
    if ($firstRow -ge 0 -and $firstRow -lt $rows.Rows.Count) { $rows.FirstDisplayedScrollingRowIndex = $firstRow }
    $rows.ClearSelection()
  } finally { $rows.ResumeLayout() }
}

$form.Show()
try {
  while ($form.Visible) {
    Update-DockerHealth
    Update-Progress
    Update-RunState
    Update-Resources
    [Windows.Forms.Application]::DoEvents()
    Start-Sleep -Milliseconds 900
  }
} finally {
  $stateTooltip.Dispose()
  if ($cancelGate) { $cancelGate.Dispose() }
}

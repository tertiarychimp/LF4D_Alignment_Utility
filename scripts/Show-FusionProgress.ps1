param([Parameter(Mandatory)][string]$StageDirectory)

# This viewer is deliberately a separate process: closing it cannot affect Docker or ZEN assembly.
Add-Type -AssemblyName System.Windows.Forms
Add-Type -AssemblyName System.Drawing
$form = New-Object System.Windows.Forms.Form
$form.Text = 'LF4D Fusion Progress'; $form.Width = 760; $form.Height = 620
$form.StartPosition = 'CenterScreen'
$summary = New-Object System.Windows.Forms.Label
$summary.Dock = 'Top'; $summary.Height = 62; $summary.Padding = [System.Windows.Forms.Padding]::new(10, 8, 0, 0)
$form.Controls.Add($summary)
$rows = New-Object System.Windows.Forms.TextBox
$rows.Dock = 'Fill'; $rows.Multiline = $true; $rows.ReadOnly = $true; $rows.ScrollBars = 'Vertical'
$rows.WordWrap = $false; $rows.Font = New-Object System.Drawing.Font('Consolas', 10)
$rows.BackColor = [System.Drawing.Color]::White; $rows.Margin = [System.Windows.Forms.Padding]::new(8)
$form.Controls.Add($rows)
$monitor = New-Object System.Windows.Forms.Label
$monitor.Dock = 'Bottom'; $monitor.Height = 105; $monitor.Padding = [System.Windows.Forms.Padding]::new(10, 8, 0, 0)
$monitor.BorderStyle = 'FixedSingle'; $monitor.Font = New-Object System.Drawing.Font('Consolas', 10)
$form.Controls.Add($monitor)

function Get-Number($value) { if ($null -eq $value) { return 0 }; return [double]$value }
function Format-ProgressTime($value) {
  if ($null -eq $value -or [string]::IsNullOrWhiteSpace([string]$value)) { return '-' }
  try { return ([DateTimeOffset]::Parse([string]$value)).ToLocalTime().ToString('yyyy-MM-dd HH:mm:ss') } catch { return [string]$value }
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
function Update-Progress {
  $overviewPath = Join-Path $StageDirectory 'progress\overview.json'
  if (!(Test-Path -LiteralPath $overviewPath)) { $summary.Text = 'Preparing adaptive fusion…'; return }
  try { $overview = Get-Content -LiteralPath $overviewPath -Raw | ConvertFrom-Json } catch { return }
  $a = $overview.resource_allocation
  $summary.Text = "Status: $($overview.status)   Workers: $($a.worker_count) x $($a.threads_per_worker) threads   CPU budget: $($a.cpu_budget)/$($a.logical_cpus)   RAM budget: {0:N1} GB`r`nJob start: $(Format-ProgressTime $overview.job_started_at_utc)   Job end: $(Format-ProgressTime $overview.job_finished_at_utc)" -f ($a.memory_budget_bytes / 1GB)
  $records = @(Get-ChildItem -LiteralPath (Join-Path $StageDirectory 'progress') -Filter 'column_*.json' -ErrorAction SilentlyContinue | ForEach-Object {
    try { $record = Get-Content -LiteralPath $_.FullName -Raw | ConvertFrom-Json } catch { return }
    $record
  } | Sort-Object column_id)
  $table = @('', '', 'Tile  Status      Worker / threads       Start                End                  Stage')
  $table += '----  ----------  ---------------------  -------------------  -------------------  -------------------------------'
  foreach ($record in $records) {
    $worker = if ($record.worker_id) { "worker {0} / {1}" -f $record.worker_id, $record.thread_count } else { 'waiting' }
    $start = Format-ProgressTime $record.column_started_at_utc
    $end = Format-ProgressTime $record.column_finished_at_utc
    $table += ('{0,4}  {1,-10}  {2,-21}  {3,-19}  {4,-19}  {5}' -f $record.column_id, $record.status, $worker, $start, $end, $record.stage)
  }
  $rows.Text = $table -join [Environment]::NewLine
}

$form.Show()
while ($form.Visible) { Update-Progress; Update-Resources; [System.Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 900 }

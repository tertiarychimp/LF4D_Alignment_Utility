param([Parameter(Mandatory)][string]$StageDirectory)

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
$form.Text = 'LF4D Fusion Progress'; $form.Width = 760; $form.Height = 620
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
$header.Controls.Add($summary)
$header.Controls.Add($health)
$form.Controls.Add($header)
$rows = New-Object System.Windows.Forms.TextBox
$rows.Dock = 'Fill'; $rows.Multiline = $true; $rows.ReadOnly = $true; $rows.ScrollBars = 'Vertical'
$rows.WordWrap = $false; $rows.Font = New-Object System.Drawing.Font('Consolas', 10)
$rows.BackColor = [System.Drawing.Color]::White; $rows.Margin = [System.Windows.Forms.Padding]::new(8)
$form.Controls.Add($rows)
$monitor = New-Object System.Windows.Forms.Label
$monitor.Dock = 'Bottom'; $monitor.Height = 105; $monitor.Padding = [System.Windows.Forms.Padding]::new(10, 8, 0, 0)
$monitor.BorderStyle = 'FixedSingle'; $monitor.Font = New-Object System.Drawing.Font('Consolas', 10)
$form.Controls.Add($monitor)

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
  $table = @('', '', 'Tile  Status      Worker threads         Total time   Stage')
  $table += '----  ----------  ---------------------  -----------  -------------------------------'
  foreach ($record in $records) {
    $threads = if ($record.thread_count) { $record.thread_count } else { 'waiting' }
    $duration = Format-Duration $record.column_started_at_epoch $record.column_finished_at_epoch
    $table += ('{0,4}  {1,-10}  {2,-21}  {3,-11}  {4}' -f $record.column_id, $record.status, $threads, $duration, $record.stage)
  }
  $rows.Text = $table -join [Environment]::NewLine
}

$form.Show()
while ($form.Visible) { Update-DockerHealth; Update-Progress; Update-Resources; [System.Windows.Forms.Application]::DoEvents(); Start-Sleep -Milliseconds 900 }

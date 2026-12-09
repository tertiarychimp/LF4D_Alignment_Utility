"""ZEN CZMAC launcher for LF4D Docker full fusion.

Set PROJECT_ROOT once to the directory containing the LF4D project scripts.
The image is selected by the LF4D_IMAGE Windows environment variable; see
ReadMe.txt in this folder.
"""
import clr
clr.AddReference("System"); clr.AddReference("System.Windows.Forms")
from System.Diagnostics import Process, ProcessStartInfo
from System.Windows.Forms import Form, ComboBox, Button, DialogResult, Label
from System.IO import Path

# Change this to the installed LF4D project directory before deploying the macro.
PROJECT_ROOT = r"D:\LF4D_Alignment_Utility"

def choose_channel(names):
    form = Form(Text="LF4D Full Fusion", Width=360, Height=145)
    form.Controls.Add(Label(Text="Registration channel", Left=15, Top=15, Width=300))
    box = ComboBox(Left=15, Top=38, Width=315, DropDownStyle=2)
    for name in names: box.Items.Add(name)
    box.SelectedIndex = 0; form.Controls.Add(box)
    ok = Button(Text="Start background fusion", Left=145, Top=75, DialogResult=DialogResult.OK)
    form.AcceptButton = ok; form.Controls.Add(ok)
    return box.SelectedIndex if form.ShowDialog() == DialogResult.OK else None

document = Zen.Application.Documents.ActiveDocument
input_path = document.FileName
if not input_path or not input_path.lower().endswith(".czi"):
    raise Exception("Save and activate a CZI image before starting LF4D Full Fusion.")
channel_names = [str(channel.Name) for channel in document.Channels]
selected = choose_channel(channel_names)
if selected is not None:
    command = '-NoProfile -ExecutionPolicy Bypass -File "{0}" -InputCzi "{1}" -RegistrationChannel {2}'.format(
        Path.Combine(PROJECT_ROOT, "scripts", "Publish-FullFusionParallel.ps1"), input_path, selected)
    psi = ProcessStartInfo("powershell.exe", command)
    psi.UseShellExecute = False; psi.CreateNoWindow = True
    Process.Start(psi)
    print("LF4D fusion started in background for " + input_path)

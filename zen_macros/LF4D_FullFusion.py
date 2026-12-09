"""ZEN CZMAC launcher for LF4D Docker fusion."""
import clr

clr.AddReference("System")
clr.AddReference("System.Drawing")
clr.AddReference("System.Windows.Forms")
clr.AddReference("Microsoft.Win32.Registry")

from Microsoft.Win32 import Registry
from System import Environment
from System.Diagnostics import Process, ProcessStartInfo
from System.Drawing import Color, Font, FontStyle, Size
from System.IO import Directory, File, Path
from System.Windows.Forms import (
    Button, CheckBox, ComboBox, ComboBoxStyle, DialogResult, FlatStyle,
    FolderBrowserDialog, Form, FormBorderStyle, FormStartPosition, Label,
    MessageBox, TextBox,
)

PROJECT_ROOT = globals().get("PROJECT_ROOT", r"D:\LF4D_Alignment_Utility")

PREFERENCES_KEY = r"HKEY_CURRENT_USER\Software\LF4D\FusionUtility"


def default_workers(processors):
    return max(1, min(12, processors // 2))


def choose_options(input_path, names):
    background = Color.FromArgb(65, 74, 96)
    foreground = Color.FromArgb(239, 242, 248)
    muted = Color.FromArgb(195, 204, 220)
    field = Color.FromArgb(53, 61, 80)
    accent = Color.FromArgb(41, 126, 210)

    form = Form(Text="LF4D Fusion Utility", ClientSize=Size(620, 330),
                FormBorderStyle=FormBorderStyle.FixedDialog, MaximizeBox=False,
                MinimizeBox=False, StartPosition=FormStartPosition.CenterScreen,
                BackColor=background, ForeColor=foreground, Font=Font("Segoe UI", 9))

    def add(control):
        form.Controls.Add(control)
        return control

    def label(text, x, y, width):
        return add(Label(Text=text, Left=x, Top=y, Width=width,
                         ForeColor=muted, AutoEllipsis=True))

    def button(text, x, y, width, color):
        return add(Button(Text=text, Left=x, Top=y, Width=width, Height=29,
                          FlatStyle=FlatStyle.Flat, BackColor=color, ForeColor=foreground))

    title = label("LF4D Fusion Utility", 18, 14, 580)
    title.ForeColor = foreground
    title.Font = Font("Segoe UI", 12, FontStyle.Bold)
    label(Path.GetFileName(input_path), 18, 44, 580)
    label("Registration channel", 18, 78, 350)
    channel = add(ComboBox(Left=18, Top=101, Width=350, DropDownStyle=ComboBoxStyle.DropDownList,
                           BackColor=field, ForeColor=foreground))
    for index, name in enumerate(names):
        channel.Items.Add("{0} (channel {1})".format(name or "Unnamed", index + 1))
    channel.SelectedIndex = 0

    label("Maximum Number of Workers", 407, 78, 195)
    workers = add(ComboBox(Left=407, Top=101, Width=195, DropDownStyle=ComboBoxStyle.DropDownList,
                           BackColor=field, ForeColor=foreground))
    for count in range(1, 13):
        workers.Items.Add(str(count))
    workers.SelectedIndex = default_workers(Environment.ProcessorCount) - 1

    label("Output folder", 18, 140, 480)
    last_output = Registry.GetValue(PREFERENCES_KEY, "LastOutputDirectory", None)
    initial_output = last_output if Directory.Exists(last_output) else Path.GetDirectoryName(input_path)
    output = add(TextBox(Left=18, Top=164, Width=480, ReadOnly=True,
                         Text=initial_output, BackColor=field, ForeColor=foreground))
    browse = button("Browse...", 510, 160, 92, field)

    def choose_folder(sender, event):
        dialog = FolderBrowserDialog()
        dialog.Description = "Choose where to save the LF4D outputs"
        dialog.SelectedPath = output.Text
        dialog.ShowNewFolderButton = True
        try:
            if dialog.ShowDialog(form) == DialogResult.OK:
                output.Text = dialog.SelectedPath
        finally:
            dialog.Dispose()

    browse.Click += choose_folder
    review = add(CheckBox(Text="Produce Quality Control check image  in parallel (takes more time)",
                          Left=18, Top=207, Width=580, Height=26, FlatStyle=FlatStyle.Flat,
                          BackColor=background, ForeColor=foreground))
    review.FlatAppearance.CheckedBackColor = accent

    open_results = add(CheckBox(Text="Open Fusion results when completed", Checked=False,
                                Left=18, Top=237, Width=580, Height=26, FlatStyle=FlatStyle.Flat,
                                BackColor=background, ForeColor=foreground))
    open_results.FlatAppearance.CheckedBackColor = accent

    start = button("Start fusion", 397, 282, 106, accent)
    cancel = button("Cancel", 510, 282, 92, field)
    cancel.DialogResult = DialogResult.Cancel
    form.CancelButton = cancel
    form.AcceptButton = start

    def accept(sender, event):
        if not Directory.Exists(output.Text):
            MessageBox.Show(form, "Select an existing output folder.", form.Text)
            return
        form.DialogResult = DialogResult.OK

    start.Click += accept
    try:
        if form.ShowDialog() == DialogResult.OK:
            return (channel.SelectedIndex, output.Text, workers.SelectedIndex + 1,
                    review.Checked, open_results.Checked)
        return None
    finally:
        form.Dispose()


def main():
    document = Zen.Application.Documents.ActiveDocument
    if document is None:
        MessageBox.Show("Save and activate a CZI image before starting LF4D Fusion Utility.")
        return
    input_path = getattr(document, "FileName", None)
    if (not input_path or not input_path.lower().endswith(".czi") or not File.Exists(input_path)
            or not hasattr(document, "Bounds") or not hasattr(document, "Metadata")):
        MessageBox.Show("Save and activate a CZI image before starting LF4D Fusion Utility.")
        return
    names = [str(document.Metadata.GetChannelName(index) or "").strip()
             for index in range(document.Bounds.SizeC)]
    if not names:
        MessageBox.Show("The active CZI has no registration channels.")
        return
    options = choose_options(input_path, names)
    if options is None:
        return
    selected, output, workers, review, open_results = options
    Registry.SetValue(PREFERENCES_KEY, "LastOutputDirectory", output)
    # A trailing directory separator must not escape the closing Windows
    # argument quote. Keep drive roots valid by appending a dot.
    if output.endswith("\\"):
        output += "."
    arguments = ('-NoProfile -ExecutionPolicy Bypass -File "{0}" -InputCzi "{1}" '
                 '-RegistrationChannel {2} -OutputDirectory "{3}" -Workers {4} '
                 '-NativeThreadsPerWorker 1 -LaunchedFromZen').format(
                     Path.Combine(PROJECT_ROOT, "scripts", "Publish-FullFusionParallel.ps1"),
                     input_path, selected, output, workers)
    if review:
        arguments += " -WriteUnfusedReview"
    if open_results:
        arguments += " -OpenResultsInZen"
    launch = ProcessStartInfo("powershell.exe", arguments)
    launch.UseShellExecute = False
    launch.CreateNoWindow = True
    try:
        Process.Start(launch).Dispose()
    except Exception as error:
        MessageBox.Show(str(error), "LF4D Fusion Failed")
        return
    print("LF4D fusion started in background for " + input_path)


main()

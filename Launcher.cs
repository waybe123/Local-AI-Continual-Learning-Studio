using System;
using System.Diagnostics;
using System.IO;
class Launcher {
 static int Main(string[] args) {
  string root=AppDomain.CurrentDomain.BaseDirectory;
  string mode=args.Length==1 && (args[0]=="--test" || args[0]=="--headless") ? args[0] : "";
  var start=new ProcessStartInfo(Path.Combine(root,@"runtime\python.exe"),"app.py "+mode);
  start.WorkingDirectory=root;
  start.UseShellExecute=false;
  var child=Process.Start(start);
  child.WaitForExit();
  return child.ExitCode;
 }
}

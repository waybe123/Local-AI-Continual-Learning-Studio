"""Run with Python 3.12 on Windows. Supply the embedded runtime directory and destination zip."""

import sys, zipfile, subprocess, tempfile
from pathlib import Path
from PIL import Image, ImageDraw

root = Path(__file__).resolve().parent
name = "LocalAIContinualLearningStudio"
accent = "#E7D3AC"
symbol = 2


def pack(runtime, out):
    with (
        tempfile.TemporaryDirectory() as tmp,
        zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=2) as z,
    ):
        im = Image.new("RGBA", (128, 128), "#201923")
        d = ImageDraw.Draw(im)
        if symbol == 0:
            for r in [20, 36, 52]:
                d.ellipse((64 - r, 64 - r, 64 + r, 64 + r), outline=accent, width=7)
        if symbol == 1:
            for i in (0, 24, 48):
                d.rectangle((16 + i, 16 + i, 64 + i, 64 + i), outline=accent, width=7)
        if symbol == 2:
            d.line([(12, 100), (44, 32), (80, 84), (116, 12)], accent, 12)
        icon = Path(tmp) / "icon.ico"
        im.save(icon)
        exe = Path(tmp) / (name + ".exe")
        subprocess.run(
            [
                r"C:\Windows\Microsoft.NET\Framework64\v4.0.30319\csc.exe",
                "/nologo",
                "/platform:x64",
                "/win32icon:" + str(icon),
                "/out:" + str(exe),
                str(root / "Launcher.cs"),
            ],
            check=True,
        )
        z.write(exe, exe.name)
        for f in runtime.rglob("*"):
            if not f.is_file() or any(
                s in ("Scripts", "__pycache__", "pip")
                or s.startswith(("pip-", "ruff-"))
                for s in f.relative_to(runtime).parts
            ):
                continue
            dest = "runtime/" + f.relative_to(runtime).as_posix()
            if f.suffix == "._pth":
                z.writestr(dest, "python312.zip\n.\n..\nimport site\n")
            else:
                z.write(f, dest)
        for f in root.iterdir():
            if f.is_file() and (
                f.suffix in (".py", ".html", ".md", ".txt", ".cs")
                or f.name == "LICENSE"
            ):
                z.write(f, f.name)


if __name__ == "__main__":
    pack(Path(sys.argv[1]), sys.argv[2])

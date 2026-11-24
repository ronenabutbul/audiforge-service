"""Re-finish one piece from the engine outputs cached in results/convert/<name>.

No engine runs. Usage: .venv-homr/bin/python refinish.py "<name>" <out dir>
Writes <out dir>/<name> (new).musicxml and keeps the job folder in <out dir>/work.
"""
import os
import shutil
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
os.environ.setdefault("TESSERACT_BIN", "/opt/homebrew/bin/tesseract")
os.environ.setdefault("TESSDATA_DIR", str(HERE / "tools" / "tessdata"))
from run_bench import merge_musicxml  # noqa: E402
from app import pipeline  # noqa: E402

name = sys.argv[1]
out = Path(sys.argv[2])
src = (HERE / "results" / "convert" / name).resolve()
work = out / "work"
if work.exists():
    shutil.rmtree(work)
work.mkdir(parents=True)
for f in list(src.glob("page_???.png")) + list(src.glob("*.omr")):
    os.symlink(f, work / f.name)
homr = merge_musicxml(sorted(src.glob("page_???.musicxml")), work / "merged.musicxml")
pipeline.prepare_homr(homr)
aud = work / "audiveris.musicxml"
shutil.copy(src / "audiveris.musicxml", aud)
result = work / f"{name}.musicxml"
rep = pipeline.finish(work, homr, aud, result, name,
                      say=lambda m: print("  " + m, flush=True))
shutil.copy(result, out / f"{name} (new).musicxml")
r = ET.parse(result).getroot()
print(len(r.find("part").findall("measure")), "bars",
      sum(1 for n in r.iter("note") if n.find("pitch") is not None), "notes",
      len(list(r.iter("harmony"))), "chords", rep.get("warnings"))

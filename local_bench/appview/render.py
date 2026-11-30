"""render.py normalised.musicxml outdir : draw with Verovio using the app viewer's options, split into pages."""
import verovio, sys, os, cairosvg
src, out = sys.argv[1], sys.argv[2]; os.makedirs(out, exist_ok=True)
verovio.enableLog(verovio.LOG_OFF)
tk=verovio.toolkit()
tk.setOptions({"font":"Bravura","scale":57,"pageWidth":1800,"pageHeight":2500,"adjustPageHeight":False,
 "breaks":"smart","header":"none","footer":"none","justifyVertically":False,
 "pageMarginTop":40,"pageMarginBottom":40,"pageMarginLeft":30,"pageMarginRight":30,"spacingStaff":12})
ok=tk.loadFile(src)
n=tk.getPageCount(); print("loaded",ok,"version",tk.getVersion(),"pages",n)
for p in range(1,n+1):
    cairosvg.svg2png(bytestring=tk.renderToSVG(p).encode(), write_to=f"{out}/app-{p:02d}.png", background_color="white")
open(out+"/log.txt","w").write(tk.getLog() or "")

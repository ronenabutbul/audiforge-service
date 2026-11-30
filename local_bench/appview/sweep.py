"""sweep.py <normalised.musicxml> <stderr log> : report Verovio's complaints and squeezed bars.
Run as: python sweep.py load file 2>log ; python sweep.py report file log"""
import verovio, sys, re, collections
mode, src = sys.argv[1], sys.argv[2]
OPT={"font":"Bravura","scale":57,"pageWidth":1800,"pageHeight":60000,"adjustPageHeight":True,
 "breaks":"smart","header":"none","footer":"none","pageMarginLeft":30,"pageMarginRight":30,"spacingStaff":12}
tk=verovio.toolkit(); tk.setOptions(OPT)
ok=tk.loadFile(src)
narrow=[]; total=0
for p in range(1,tk.getPageCount()+1):
    svg=tk.renderToSVG(p)
    parts=re.split(r'(?=<g [^>]*class="measure")', svg)
    for chunk in parts[1:]:
        mid=re.search(r'id="([^"]+)"', chunk).group(1)
        xs=re.search(r'class="staff"[^>]*>\s*<path d="M(\d+) \d+ L(\d+) \d+"', chunk)
        total+=1
        if xs and int(xs.group(2))-int(xs.group(1))<350: narrow.append((mid,int(xs.group(2))-int(xs.group(1))))
mei=tk.getMEI()
num={}
for m in re.finditer(r'<measure ([^>]*)>', mei):
    a=dict(re.findall(r'([\w:]+)="([^"]*)"', m.group(1))); num[a.get("xml:id")]=a.get("n")
sys.stdout.write(f"loaded {ok} bars drawn {total} squeezed {[(num.get(i,i),w) for i,w in narrow][:30]}\n")

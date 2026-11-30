"""vrv.py src out.png lo hi : Verovio render of bars lo..hi (by position, 1-based)."""
import verovio, sys, copy, cairosvg, xml.etree.ElementTree as ET
src, out, lo, hi = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
t=ET.parse(src); part=t.getroot().find("part"); ms=part.findall("measure")
state={}
for m in ms[:lo-1]:
    for a in m.findall("attributes"):
        for c in a:
            key=(c.tag,c.get("number"))
            if c.tag in("divisions","key","time","staves","clef","transpose"): state[key]=c
first=ms[lo-1]
if state:
    a=ET.Element("attributes")
    order=["divisions","key","time","staves","clef","transpose"]
    own={(c.tag,c.get("number")) for x in first.findall("attributes") for c in x}
    for k in sorted(state,key=lambda k:(order.index(k[0]),k[1] or "")):
        if k not in own: a.append(copy.deepcopy(state[k]))
    first.insert(0,a)
for i,m in enumerate(ms):
    if not (lo-1<=i<hi): part.remove(m)
tmp=out+".musicxml"; t.write(tmp,encoding="UTF-8",xml_declaration=True)
verovio.enableLog(verovio.LOG_OFF)
tk=verovio.toolkit()
tk.setOptions({"pageWidth":2400,"pageHeight":3000,"adjustPageHeight":True,"breaks":"auto","scale":40,"header":"none","footer":"none"})
tk.loadFile(tmp)
cairosvg.svg2png(bytestring=tk.renderToSVG(1).encode(), write_to=out, background_color="white")
mei=tk.getMEI(); print(out,"mRpt",mei.count("<mRpt"),"notes",mei.count("<note "))

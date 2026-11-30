// norm.js in.musicxml out.musicxml : the app render layer's own normaliser, run on the Mac.
const fs=require('fs'); const {JSDOM}=require('jsdom');
const dom=new JSDOM('<!doctype html><html><body></body></html>');
const w=dom.window;
global.window=w; global.document=w.document; global.DOMParser=w.DOMParser; global.XMLSerializer=w.XMLSerializer; global.performance=require('perf_hooks').performance;
const layer=fs.readFileSync(process.env.SYNCSHEET_RENDER_LAYER || require("path").join(__dirname, "..", "..", "..", "sheets app", "syncsheet", "assets", "osmd", "verovio_render_layer.js"),'utf8');
eval(layer);
const V=w.VerovioRenderLayer;
const xml=fs.readFileSync(process.argv[2],'utf8');
const doc=V.parseDocument(xml);
V.normaliseDocument(doc);
if(process.argv[4]==='collapse') V.collapseRestRuns(doc);
fs.writeFileSync(process.argv[3], new w.XMLSerializer().serializeToString(doc));
console.log('normalised', process.argv[3]);

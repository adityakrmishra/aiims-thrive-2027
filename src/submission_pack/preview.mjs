// Offline Word preview through the local bundled document layout engine.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL, fileURLToPath } from 'node:url';
const runtime=path.resolve(path.dirname(process.execPath),'..','node_modules','@oai','artifact-tool');
const local=rel=>import(pathToFileURL(path.join(runtime,rel)).href);
const {Canvas}=await local('node_modules/skia-canvas/lib/index.mjs');
const {DocumentFile,layoutDocumentPages,drawDocumentToCtx}=await local('dist/artifact_tool.mjs');
const base=fileURLToPath(new URL('../../data/submission_pack/',import.meta.url));
const doc=await DocumentFile.importDocx(fs.readFileSync(path.join(base,'THRIVE_2027_ABSTRACT_FORMATTED.docx')));
const probe=new Canvas(10,10);
probe.gpu=false;
const pages=layoutDocumentPages(doc,probe.getContext('2d'));
console.log('pages',pages.length);
for(const [i,layout] of pages.entries()){
    const c=new Canvas(Math.ceil(layout.widthPx),Math.ceil(layout.heightPx));
    c.gpu=false;
    const ctx=c.getContext('2d');
    ctx.fillStyle='#ffffff';
    ctx.fillRect(0,0,c.width,c.height);
    drawDocumentToCtx(doc,ctx,{pageIndex:i,clear:false,drawPageOutline:false});
    const f=path.join(base,'qa','page-'+(i+1)+'.png');
    fs.writeFileSync(f,await c.toBuffer('png'));
    console.log(f,c.width,c.height);
}

// Verify an unchanged Chrome page against its actual five POST responses from SSH PC.
// From a workstation with Node 20+, Chrome and the PC SSH alias:
// node scripts/check_v4_browser.mjs [--output artifacts/sig_v4/deployment] [--chrome /path/to/chrome]
import assert from 'node:assert/strict';
import {execFile, spawn} from 'node:child_process';
import {createHash} from 'node:crypto';
import {once} from 'node:events';
import {accessSync, constants, mkdtempSync, mkdirSync, rmSync, writeFileSync, renameSync} from 'node:fs';
import net from 'node:net';
import {tmpdir} from 'node:os';
import {basename, join, resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {parseArgs, promisify} from 'node:util';

const {values:args} = parseArgs({options:{chrome:{type:'string'},
  checkpoint:{type:'string',default:'best_v4'}, output:{type:'string'}}});
assert(['best_v4','best_v4_1'].includes(args.checkpoint),'Unsupported checkpoint alias');
const releaseDir = args.checkpoint === 'best_v4_1' ? 'sig_v4_1' : 'sig_v4';
const run = promisify(execFile);
const hash = bytes => createHash('sha256').update(bytes).digest('hex');
const tmp = mkdtempSync(join(tmpdir(), 'sig-v4-browser-'));
const out = resolve(args.output || 'artifacts/'+releaseDir+'/deployment');
const chrome = [args.chrome,process.env.CHROME_BIN,'/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome','/usr/bin/chromium','/usr/bin/chromium-browser'].filter(Boolean).find(path => {
    try {accessSync(path,constants.X_OK);return true;} catch {return false;}
  });
const remote = 'cd ~/project/dl/final && ';
const quoteShell = s => "'" + s.replaceAll("'","'\"'\"'") + "'";
const python = `import base64, hashlib, json
from pathlib import Path
h=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
manifest=Path("data/sig_v3/val_names.jsonl")
assert h(manifest)=="e6112661d76f3e68ef0df108a81d03c05edf1137d5863f6e05c472d289865ffa"
row=json.loads(manifest.read_text().splitlines()[0])
assert row["split"]=="val" and Path(row["image"]).is_relative_to("data/sig_v3/images/val_names")
image=Path(row["image"])
selection=Path("artifacts/${releaseDir}/decode/selection.json")
print(json.dumps({"selection_sha256":h(selection),"checkpoint_sha256":json.loads(selection.read_bytes())["checkpoint_sha256"],
  "assets_sha256":{p:h(Path("demo",p)) for p in ["app.js","index.html","style.css"]},
  "manifest":str(manifest),"manifest_sha256":h(manifest),"manifest_line":1,"row":row,
  "image_sha256":h(image),"image_b64":base64.b64encode(image.read_bytes()).decode()}))`;
let browser, tunnel;
let tunnelLog='';
function watch(child) {child.on('error',error => {tunnelLog += error.message;}); return child;}
async function stop(child) {
  if (!child || child.exitCode!==null || child.signalCode) return;
  const stopped=once(child,'close').catch(()=>{});
  child.kill('SIGTERM');
  await Promise.race([stopped,sleep(1500)]);
}
async function freePort() {
  const server=net.createServer();
  server.listen(0,'127.0.0.1'); await once(server,'listening');
  const port=server.address().port;
  await new Promise(resolve => server.close(resolve));
  return port;
}
function openChrome() {
  browser=watch(spawn(chrome,['--headless=new','--remote-debugging-pipe','--disable-extensions','--no-first-run',
    '--no-default-browser-check','--disable-background-networking','--disable-component-update','--lang=zh-CN',
    '--user-data-dir='+join(tmp,'profile'),'about:blank'],{stdio:['ignore','ignore','pipe','pipe','pipe']}));
  const pending=new Map(), events=new Map();
  let id=0, buffer=Buffer.alloc(0), session;
  function fail(error) {for(const item of pending.values()) item.reject(error); pending.clear();}
  browser.on('error',fail);
  browser.on('exit',code => fail(new Error('Chrome exited: '+code)));
  browser.stdio[3].on('error',fail);
  browser.stdio[4].on('data',chunk => {
    buffer=Buffer.concat([buffer,chunk]);
    let end;
    while ((end=buffer.indexOf(0))>=0) {
      const m=JSON.parse(buffer.subarray(0,end).toString());
      buffer=buffer.subarray(end+1);
      if (m.id) {
        const p=pending.get(m.id);
        if (!p) continue;
        clearTimeout(p.timer);pending.delete(m.id);
        if (m.error) p.reject(new Error(m.error.message)); else p.resolve(m.result);
      } else if (m.sessionId===session) events.get(m.method)?.(m.params);
    }
  });
  function call(method,params={},sid=session) {
    const n=++id;
    return new Promise((resolve,reject)=>{
      const timer=setTimeout(()=>{pending.delete(n);reject(new Error('CDP timeout: '+method));},15000);
      pending.set(n,{resolve,reject,timer});
      browser.stdio[3].write(JSON.stringify({id:n,method,params,sessionId:sid})+'\0');
    });
  }
  async function evaluate(expression) {
    const r=await call('Runtime.evaluate',{expression,awaitPromise:true,returnByValue:true});
    if(r.exceptionDetails)throw new Error(r.exceptionDetails.exception?.description||r.exceptionDetails.text);
    return r.result.value;
  }
  return {call,evaluate,events,attach(sid){session=sid;}};
}
const domSnapshot = `(() => {
  const q=s=>document.querySelector(s);
  const visible=e=>e.checkVisibility() && e.getBoundingClientRect().height>0;
  return {
    state:q('#state').textContent,error:q('#error').textContent,text:q('#prediction').textContent,
    candidate_visible:visible(q('#candidatePanel')) && q('#candidatePanel').open,
    candidate_lines:[...q('#candidateList').children].filter(visible).map(li=>[li.firstElementChild.textContent,li.lastElementChild.textContent]),
    trace_visible:visible(q('#tracePanel')) && q('#tracePanel').open,
    trace_lines:[...q('#traceList').children].filter(visible).map(li=>li.textContent),
    trace_dom_count:q('#traceList').children.length,
    input_name:q('#file').files[0]?.name, algorithm:q('#ocrAlgorithm').value,mode:q('#ocrMode').value,pool:q('#ocrPool').value
  }
})()`;
try {
  assert(chrome,'Chrome/Chromium absent (use --chrome).');
  const p=JSON.parse((await run('ssh',['PC',remote+'.venv/bin/python -c '+quoteShell(python)])).stdout);
  const bytes=Buffer.from(p.image_b64,'base64');delete p.image_b64;
  assert.equal(hash(bytes),p.image_sha256);
  const imagePath=join(tmp,basename(p.row.image));writeFileSync(imagePath,bytes);
  const port=await freePort(),url='http://127.0.0.1:'+port;
  tunnel=watch(spawn('ssh',['-tt','-n','-o','ExitOnForwardFailure=yes','-L',`127.0.0.1:${port}:127.0.0.1:${port}`,
    'PC',remote+`exec .venv/bin/python -u demo_server.py --checkpoint ${args.checkpoint} --device cpu --port ${port}`],
    {stdio:['ignore','pipe','pipe']}));
  for(const stream of [tunnel.stdout,tunnel.stderr])stream.on('data',b=>{tunnelLog=(tunnelLog+b).slice(-3000);});
  let status;
  for(let i=0;i<120 && !status;i++) {
    if(tunnel.exitCode!==null)throw Error('PC HTTP startup failed: '+tunnelLog);
    try {const r=await fetch(url+'/api/status',{signal:AbortSignal.timeout(750)}); if(r.ok)status=await r.json();} catch {}
    if(!status) await sleep(400);
  }
  assert(status,'PC HTTP server did not become ready. '+tunnelLog);
  assert.equal(status.checkpoint_sha256,p.checkpoint_sha256);
  if(args.checkpoint==='best_v4_1')assert.equal(status.decoding_release,args.checkpoint);
  assert.equal(status.device,'CPU');assert.deepEqual(status.allowed_n,[8,16]);
  assert.equal(status.default_mode,'signature');
  for(const [file,route] of [['app.js','/app.js'],['index.html','/'],['style.css','/style.css']]) {
    assert.equal(hash(Buffer.from(await (await fetch(url+route)).arrayBuffer())),p.assets_sha256[file]);
  }
  const {call,evaluate,events,attach}=openChrome();
  const info=await call('Browser.getVersion');
  const {targetId}=await call('Target.createTarget',{url:'about:blank'});
  attach((await call('Target.attachToTarget',{targetId,flatten:true})).sessionId);
  await call('Emulation.setDeviceMetricsOverride',{width:1280,height:940,deviceScaleFactor:1,mobile:false});
  const posts=[];
  let captureError;
  events.set('Fetch.requestPaused',event=>{
    (async()=>{
      try {
        const raw=await call('Fetch.getResponseBody',{requestId:event.requestId});
        const body=JSON.parse(raw.base64Encoded?Buffer.from(raw.body,'base64').toString():raw.body);
        const headers=Object.fromEntries(Object.entries(event.request.headers).map(([k,v])=>[k.toLowerCase(),v]));
        posts.push({http_status:event.responseStatusCode,method:event.request.method,path:new URL(event.request.url).pathname,
          request_decode:headers['x-ocr-decode'],request_mode:headers['x-ocr-mode'],request_n:headers['x-ocr-num-candidates']||null,body});
      } finally {await call('Fetch.continueRequest',{requestId:event.requestId});}
    })().catch(error=>{captureError=error;});
  });
  await call('Fetch.enable',{patterns:[{urlPattern:'*/api/recognize',requestStage:'Response'}]});
  async function until(expression,timeout=60000) {
    const start=Date.now();
    while(!await evaluate(expression)) {
      if(captureError)throw captureError;
      if(Date.now()-start>=timeout)throw Error('Browser never reached '+expression);
      await sleep(45);
    }
  }
  await call('Page.navigate',{url});
  await until("document.querySelector('#device')?.classList.contains('ready')");
  const {root}=await call('DOM.getDocument');
  const {nodeId}=await call('DOM.querySelector',{nodeId:root.nodeId,selector:'#file'});
  await call('DOM.setFileInputFiles',{nodeId,files:[imagePath]});
  await until("!document.querySelector('#recognize').disabled");
  assert.equal(await evaluate(`(async()=>Array.from(new Uint8Array(await crypto.subtle.digest('SHA-256',
    await document.querySelector('#file').files[0].arrayBuffer())),n=>n.toString(16).padStart(2,'0')).join(''))()`),p.image_sha256);
  const cases=[['greedy',null],['beam',null],['progressive',null],['best_of_n',8],['best_of_n',16]], tests=[];
  let screenshot;
  for(const [decode,n] of cases) {
    await evaluate(`(()=>{const s=document.querySelector('#ocrAlgorithm');s.value=${JSON.stringify(decode)};
      s.dispatchEvent(new Event('change',{bubbles:true}));
      if(${n}!==null){const q=document.querySelector('#ocrPool');q.value=String(${n});q.dispatchEvent(new Event('change',{bubbles:true}));}})()`);
    const reset=await evaluate(domSnapshot);
    assert.equal(reset.state,'已载入');assert.equal(reset.trace_visible,false);assert.deepEqual(reset.trace_lines,[]);
    assert.equal(reset.candidate_visible,false);assert.deepEqual(reset.candidate_lines,[]);
    await evaluate("document.querySelector('#recognize').click()");
    await until("document.querySelector('#state').textContent==='已完成' || !document.querySelector('#error').hidden");
    const ui=await evaluate(domSnapshot), http=posts.at(-1);
    assert.equal(ui.error,'');assert.equal(posts.length,tests.length+1);
    assert.equal(http.method,'POST');assert.equal(http.http_status,200);assert.equal(http.path,'/api/recognize');
    assert.equal(http.request_decode,decode);assert.equal(http.request_mode,'signature');
    assert.equal(http.request_n,n===null?null:String(n));assert.equal(http.body.decode,decode);
    if(n!==null)assert.equal(http.body.num_candidates,n);
    assert.equal(ui.algorithm,decode);assert.equal(ui.mode,'signature');assert.equal(ui.input_name,basename(imagePath));
    assert.equal(ui.text,http.body.text || '（未识别出字符）');
    const candidates=(http.body.candidates||[]).slice(0,3).map(c=>[c.text||'（空串）',c.score.toFixed(3)]);
    assert.deepEqual(ui.candidate_lines,candidates);
    assert.equal(ui.candidate_visible,candidates.length>0);
    const trace=http.body.trace||[];
    if(decode==='progressive') {
      assert(trace.length>0);assert(trace.every(t=>t.prefixes.length>0));
      assert.equal(ui.trace_visible,true);
      assert.deepEqual(ui.trace_lines,trace.map(t=>(t.step===1?'首字':'第 '+t.step+' 字')+'　'+t.prefixes.join('、')));
      const shot=await call('Page.captureScreenshot',{format:'png',captureBeyondViewport:true});
      screenshot=Buffer.from(shot.data,'base64');
    } else {
      assert.equal(ui.trace_visible,false);assert.deepEqual(ui.trace_lines,[]);assert.equal(ui.trace_dom_count,0);
    }
    tests.push({decode,num_candidates:n,visible_trace_after_switch:reset.trace_visible,
      visible_candidates_after_switch:reset.candidate_visible,web:ui,http});
  }
  assert.equal(posts.length,5);assert(screenshot?.length>1000);
  const outputPng='browser_progressive.png', outputJson='browser_check.json';
  const receipt={status:'passed',input_policy:'first row of the development val_names manifest, selected before inference',
    origin:`PC loopback ${args.checkpoint} HTTP (CPU) over SSH local forwarding`,browser:info.product,capture:'Chrome DevTools Fetch.response stage, unchanged production DOM',
    viewport:[1280,940],provenance:p,api_status:status,readout:tests,screenshot:{name:outputPng,sha256:hash(screenshot)},
    stale_trace_hidden_on_best8_switch:!tests[3].visible_trace_after_switch,
    stale_trace_nodes_after_best8_response:tests[3].web.trace_dom_count,verified_requests:posts.length};
  mkdirSync(out,{recursive:true});
  writeFileSync(join(out,outputPng+'.part'),screenshot);
  renameSync(join(out,outputPng+'.part'),join(out,outputPng));
  writeFileSync(join(out,outputJson+'.part'),JSON.stringify(receipt,null,2)+'\n');
  renameSync(join(out,outputJson+'.part'),join(out,outputJson));
  console.log(JSON.stringify({status:receipt.status,requests:posts.length,displayed:tests.map(t=>[t.decode,t.num_candidates,t.web.candidate_lines.length,t.web.trace_lines.length]),screenshot_sha256:hash(screenshot)}));
} finally {
  await stop(browser);await stop(tunnel);
  rmSync(tmp,{recursive:true,force:true,maxRetries:3});
}

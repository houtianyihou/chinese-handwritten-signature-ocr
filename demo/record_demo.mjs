// Record the actual browser interface while it sends one image to the running OCR API.
// Requires Node.js 20+, Chrome/Chromium and FFmpeg on the computer doing the recording.
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {accessSync, constants, existsSync, mkdtempSync, readFileSync, renameSync, rmSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {tmpdir} from 'node:os';
import {basename, dirname, join, resolve} from 'node:path';
import {setTimeout as sleep} from 'node:timers/promises';
import {parseArgs} from 'node:util';

const {values: args} = parseArgs({options: {
  url: {type:'string', default:'http://127.0.0.1:8765'},
  image: {type:'string'}, output: {type:'string'}, source: {type:'string'},
  mode: {type:'string'}, decode: {type:'string'}, 'num-candidates': {type:'string'}, reference: {type:'string'}, metadata: {type:'string'}, chrome: {type:'string'},
}});
if (!args.image || !args.output || !['public', 'personal', 'msds'].includes(args.source)) {
  throw new Error('Usage: node demo/record_demo.mjs --image file.png --source public|personal|msds --output file.mp4 [--reference text] [--mode legacy|general|signature] [--metadata file.json] [--url URL] [--chrome PATH]');
}
const imagePath = resolve(args.image);
const output = resolve(args.output);
if (existsSync(output) || (args.metadata && existsSync(args.metadata))) {
  throw new Error('Output exists. Choose a new output filename.');
}
const url = new URL(args.url);
url.searchParams.set('source', args.source);
if (args.reference && ['public','msds'].includes(args.source)) url.searchParams.set('reference', args.reference);
const bytes = readFileSync(imagePath);
if (!bytes.length || bytes.length > 8 * 1024 * 1024) throw new Error('Input must be 1 byte to 8 MiB.');
const paths = [args.chrome, process.env.CHROME_BIN,
  '/Applications/Google Chrome.app/Contents/MacOS/Google Chrome',
  '/usr/bin/google-chrome', '/usr/bin/google-chrome-stable', '/usr/bin/chromium', '/usr/bin/chromium-browser',
].filter(Boolean);
const chrome = paths.find(path => {try {accessSync(path, constants.X_OK); return true;} catch {return false;}});
if (!chrome) throw new Error('Chrome/Chromium missing. Specify --chrome /path/to/browser.');
const profile = mkdtempSync(join(tmpdir(), 'signocr-chrome-'));
const tempOutDir = mkdtempSync(join(dirname(output), '.recording-'));
const partial = join(tempOutDir, 'capture.mp4');
const browser = spawn(chrome, ['--headless=new','--remote-debugging-pipe','--disable-extensions',
  '--no-first-run','--no-default-browser-check','--disable-background-networking',
  '--disable-component-update','--lang=zh-CN', '--user-data-dir=' + profile, 'about:blank'],
  {stdio:['ignore','ignore','pipe','pipe','pipe']});
let diagnostic = '';
browser.stderr.on('data', chunk => {diagnostic = (diagnostic + chunk).slice(-1600);});
let next = 0;
let buffer = Buffer.alloc(0);
const waiting = new Map();
let session;
const recognitionResponses = [];
let encoder;
let recordingFailure;
function stopCalls(error) {
  for (const callback of waiting.values()) callback.reject(error);
  waiting.clear();
}
browser.on('error', stopCalls);
browser.on('exit', (code) => stopCalls(new Error('Chrome closed: ' + code + ' ' + diagnostic)));
browser.stdio[3].on('error', stopCalls);
browser.stdio[4].on('data', chunk => {
  buffer = Buffer.concat([buffer, chunk]);
  let end;
  while ((end = buffer.indexOf(0)) !== -1) {
    const message = JSON.parse(buffer.subarray(0, end).toString());
    buffer = buffer.subarray(end + 1);
    if (message.sessionId === session && message.method === 'Network.responseReceived' &&
        new URL(message.params.response.url).pathname === '/api/recognize') {
      recognitionResponses.push({requestId:message.params.requestId,status:message.params.response.status});
    }
    const callback = waiting.get(message.id);
    if (!callback) continue;
    waiting.delete(message.id);
    if (message.error) callback.reject(new Error(message.error.message));
    else callback.resolve(message.result);
  }
});
function call(method, params={}, sid=session) {
  const id = ++next;
  return new Promise((resolve, reject) => {
    if (browser.exitCode !== null || browser.signalCode) return reject(new Error('Chrome exited. ' + diagnostic));
    const timeout = setTimeout(() => {waiting.delete(id); reject(new Error('Chrome timed out: ' + method));}, 15000);
    waiting.set(id, {
      resolve: result => {clearTimeout(timeout); resolve(result);},
      reject: error => {clearTimeout(timeout); reject(error);},
    });
    browser.stdio[3].write(JSON.stringify({id, method, params, sessionId:sid}) + '\0');
  });
}
async function evaluate(expression) {
  const reply = await call('Runtime.evaluate', {expression, awaitPromise:true, returnByValue:true});
  if (reply.exceptionDetails) throw new Error(reply.exceptionDetails.text);
  return reply.result.value;
}
async function until(expression, timeout=12000) {
  const start = Date.now();
  while (!await evaluate(expression)) {
    if (Date.now()-start > timeout) throw new Error('Browser did not become ready. Check the server and SSH tunnel.');
    await sleep(80);
  }
}
try {
  const {targetId} = await call('Target.createTarget',{url:'about:blank'});
  ({sessionId:session} = await call('Target.attachToTarget',{targetId, flatten:true}));
  if (args.decode) await call('Network.enable',{
    maxTotalBufferSize: 32*1024*1024, maxResourceBufferSize: 4*1024*1024
  });
  await call('Emulation.setDeviceMetricsOverride',{width:1280,height:720,deviceScaleFactor:1,mobile:false});
  await call('Page.navigate',{url:url.href});
  await until("document.getElementById('device')?.classList.contains('ready')");
  const modelStatus = await evaluate("fetch('/api/status').then(r=>r.json())");
  if (args.decode) {
    // Chrome may discard inspector resource bodies. Keep a read-only clone of
    // each real fetch response as an independent fallback without replaying a request.
    await evaluate(`(() => {
      const original = window.fetch.bind(window);
      window.__sigNetworkReceipts = [];
      window.fetch = async (...args) => {
        const response = await original(...args);
        if (new URL(response.url).pathname === '/api/recognize') {
          window.__sigNetworkReceipts.push({status:response.status,body:await response.clone().json()});
        }
        return response;
      };
    })()`);
  }
  if (args.mode) {
    if (!modelStatus.modes?.includes(args.mode)) throw new Error('Unsupported OCR mode: ' + args.mode);
    await evaluate("document.getElementById('ocrMode').value=" + JSON.stringify(args.mode));
  }
  const modes = args.decode === 'all' ? modelStatus.decoders : [args.decode];
  const observed = [];
  let step = 0;
  async function selectAlgorithm(algo) {
    if (!algo) return;
    if (!modelStatus.decoders?.includes(algo)) throw new Error('Decoder unavailable: '+algo);
    await evaluate("(()=>{const s=document.querySelector('#ocrAlgorithm');s.value="+JSON.stringify(algo)+
      ";s.dispatchEvent(new Event('change'));})()");
    if (algo === 'best_of_n' && args['num-candidates']) {
      await evaluate("(()=>{const s=document.querySelector('#ocrPool');s.value="+JSON.stringify(args['num-candidates'])+
        ";if(!s.value)throw Error('Unsupported N');s.dispatchEvent(new Event('change'));})()");
    }
  }
  await selectAlgorithm(modes[step]);
  const {root} = await call('DOM.getDocument');
  const {nodeId} = await call('DOM.querySelector',{nodeId:root.nodeId,selector:'#file'});
  encoder = spawn('ffmpeg',['-hide_banner','-loglevel','error','-nostdin','-f','image2pipe',
    '-framerate','6','-i','pipe:0','-vf','fps=24,format=yuv420p','-c:v','libx264',
    '-crf','19','-preset','veryfast','-movflags','+faststart',partial],{stdio:['pipe','ignore','inherit']});
  const encodingDone = new Promise(resolve => {
    encoder.on('error', error => {recordingFailure=error; resolve(null);});
    encoder.on('close', resolve);
  });
  encoder.stdin.on('error', error => {recordingFailure=error;});
  const start = Date.now();
  let resultAt = null;
  let result;
  let n = 0;
  while (n < 660) {
    if (recordingFailure) throw recordingFailure;
    if (n === 12) {
      await call('DOM.setFileInputFiles',{nodeId,files:[imagePath]});
      await until("!document.getElementById('recognize').disabled");
    }
    if (n === 33) {
      await evaluate("document.getElementById('recognize').click()");
    }
    if (n >= 33 && resultAt === null) {
      result = await evaluate(`(() => ({
        state: document.getElementById('state').textContent,
        error: document.getElementById('error').textContent,
        text: document.getElementById('prediction').textContent,
        device: document.getElementById('device').textContent,
        elapsed: document.getElementById('elapsed').textContent,
        candidates: Array.from(document.querySelectorAll('#candidatePanel:not([hidden]) li')).map(li => [li.firstElementChild.textContent,li.lastElementChild.textContent])
      }))()`);
      if (result.error) throw new Error(result.error);
      if (result.state === '已完成') {
        resultAt = n;
        const decode = modes[step] || modelStatus.default_decode || 'original';
        const displayedText = result.text === '（未识别出字符）' ? '' : result.text;
        const item = {decode,text:displayedText,candidates:result.candidates,elapsed_ms:parseFloat(result.elapsed)};
        if (args.decode) {
          const receipt = recognitionResponses[step];
          if (!receipt || recognitionResponses.length !== step+1 || receipt.status !== 200)
            throw new Error('Missing successful HTTP inference response for '+decode);
          const cloned = await evaluate('window.__sigNetworkReceipts['+step+']');
          if (!cloned || cloned.status !== receipt.status) throw new Error('Fetch response missing for '+decode);
          let body = cloned.body;
          item.http_capture_source = 'Network.responseReceived + fetch Response.clone';
          try {
            const raw = await call('Network.getResponseBody',{requestId:receipt.requestId});
            const captured = JSON.parse(raw.base64Encoded ? Buffer.from(raw.body,'base64').toString() : raw.body);
            if (JSON.stringify(captured) !== JSON.stringify(cloned.body)) throw new Error('HTTP body copies disagree');
            body = captured;
            item.http_capture_source = 'CDP Network.getResponseBody and fetch Response.clone';
          } catch (e) {
            if (!/inspector cache|identifier|resource with given/i.test(e.message)) throw e;
          }
          const shown = (body.candidates || []).slice(0,3).map(candidate =>
            [candidate.text || '（空串）',candidate.score.toFixed(3)]);
          if (body.decode !== decode || body.text !== displayedText ||
              JSON.stringify(shown) !== JSON.stringify(result.candidates) ||
              body.elapsed_ms !== item.elapsed_ms || (args.mode && body.mode !== args.mode))
            throw new Error('Displayed OCR differs from the actual HTTP response for '+decode);
          item.http_status = receipt.status;
          item.http_response = body;
          item.matches_web = true;
        }
        observed.push(item);
      }
    }
    const shot = await call('Page.captureScreenshot',{format:'png'});
    if (!encoder.stdin.write(Buffer.from(shot.data,'base64'))) await once(encoder.stdin,'drain');
    n++;
    if (resultAt !== null && n >= resultAt + (step === modes.length-1 ? 54 : 20)) {
      if (++step === modes.length) break;
      await selectAlgorithm(modes[step]);
      await evaluate("document.getElementById('recognize').click()");
      resultAt = null;
    }
    await sleep(Math.max(0,start + n*1000/6 - Date.now()));
  }
  if (resultAt === null) throw new Error('Inference did not return during recording.');
  encoder.stdin.end();
  if (await encodingDone !== 0 || recordingFailure) throw recordingFailure || new Error('FFmpeg export failed.');
  const report = {
    ...(args.decode ? {decoding_steps:observed} : {}),
    stage:modelStatus.stage, checkpoint_sha256:modelStatus.checkpoint_sha256,
    mode:args.mode || modelStatus.default_mode, source: args.source, image: basename(imagePath), image_sha256:createHash('sha256').update(bytes).digest('hex'),
    reference: ['public','msds'].includes(args.source) ? args.reference ?? null : null,
    prediction: result.text === '（未识别出字符）' ? '' : result.text, displayed_device:result.device,
    inference_ms:parseFloat(result.elapsed), duration_seconds:n/6, frame_size:[1280,720],
  };
  renameSync(partial, output);
  if (args.metadata) writeFileSync(resolve(args.metadata), JSON.stringify(report,null,2)+'\n',{flag:'wx'});
  console.log(JSON.stringify(report,null,2));
} finally {
  if (encoder && encoder.exitCode===null) encoder.kill();
  if (browser.exitCode===null && !browser.signalCode) {
    const terminated = once(browser,'close').catch(() => {});
    browser.kill();
    await Promise.race([terminated,sleep(2000)]);
  }
  rmSync(profile,{recursive:true,force:true,maxRetries:3});
  rmSync(tempOutDir,{recursive:true,force:true});
}

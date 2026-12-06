"""Compare old CLI commands against the exact previous release on one held-out validation image."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from sig_v3_protocol import ROOT,V3,store

def web(checkout, weight, image, env):
    # Run each serving implementation in its own interpreter so imports cannot cross versions.
    program = """
import json,sys,threading,urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from demo_server import make_handler
handler=make_handler(sys.argv[1],"cpu")
server=ThreadingHTTPServer(("127.0.0.1",0),handler)
thread=threading.Thread(target=server.serve_forever,daemon=True)
thread.start()
host=f"http://127.0.0.1:{server.server_port}"
try:
    with urllib.request.urlopen(host+"/api/status") as r:
        status=json.load(r)
    req=urllib.request.Request(host+"/api/recognize",data=Path(sys.argv[2]).read_bytes(),
                               headers={"X-Signature-OCR":"1","Content-Type":"image/png"})
    with urllib.request.urlopen(req) as r:
        body=json.load(r)
    print(json.dumps({"status":{k:status[k] for k in ("device","modes","default_mode","stage","checkpoint_sha256")},
                      "prediction":{k:body[k] for k in ("text","device","mode")}},ensure_ascii=False))
finally:
    server.shutdown()
    thread.join()
    server.server_close()
    handler.shutdown_worker()
"""
    return json.loads(subprocess.check_output([sys.executable,"-c",program,weight,str(image)],
                                              cwd=checkout,env=env,text=True))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle",type=Path,default=ROOT/"artifacts/sig_v2/delivery/signature-ocr-sig-v2.bundle")
    args=parser.parse_args()
    first=json.loads((ROOT/"data/sig_v2/val_names.jsonl").read_text().splitlines()[0])
    image=ROOT/first["image"]
    env={**os.environ,"HF_HUB_OFFLINE":"1","TRANSFORMERS_OFFLINE":"1","OMP_NUM_THREADS":"2"}
    commands=[[],["--checkpoint","artifacts/hwdb12_mix/model.pt"],
              ["--checkpoint","artifacts/hwdb12_mix/model.pt","--mode","signature"],["--checkpoint","best"]]
    with tempfile.TemporaryDirectory(prefix="sig-v3-prior-release-") as tmp:
        other=Path(tmp)/"repo"
        subprocess.run(["git","clone","-q",str(args.bundle.resolve()),str(other)],check=True)
        rows=[]
        for cmd in commands:
            result=[]
            for checkout in (other,ROOT):
                raw=subprocess.check_output([sys.executable,"infer.py",str(image),"--device","cpu",*cmd],
                                            cwd=checkout,env=env,text=True)
                result.append(json.loads(raw))
            if result[0]!=result[1]:
                raise ValueError(f"Old command output changed: {cmd} {result}")
            rows.append({"arguments":cmd,"old_output":result[0],"current_output":result[1]})
        web_rows=[]
        for weight in ("artifacts/model.pt","artifacts/hwdb12_mix/model.pt","best"):
            old=web(other,weight,image,env)
            new=web(ROOT,weight,image,env)
            assert old==new, (weight,old,new)
            web_rows.append({"checkpoint":weight,"old":old,"current":new})
        version=subprocess.check_output(["git","rev-parse","HEAD"],cwd=other,text=True).strip()
    store(V3/"deployment/legacy_compatibility.json",
          {"historical_commit":version,"domain":"V2 validation","image":first["image"],
           "reference":first["text"],"device":"cpu","commands":rows,"web_defaults":web_rows})
    print(f"{len(rows)} historical commands matched {version[:8]} byte-for-byte at the JSON level")
if __name__=="__main__":
    main()

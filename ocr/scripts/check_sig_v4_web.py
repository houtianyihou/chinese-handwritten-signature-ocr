"""Send each of the 58 signature probes to the real HTTP handler with each locked algorithm."""
import gzip
from http.server import ThreadingHTTPServer
import json
from pathlib import Path
import threading
import urllib.request

from check_sig_v4_suite import method_args
from demo_server import make_handler
from eval_sig_v4 import EVAL, test_rows
from lock_sig_v4 import LOCK,verify
from sig_v4_protocol import METHODS,V4,sha,store

def main():
    verify()
    handler=make_handler("best_v4","cuda")
    server=ThreadingHTTPServer(("127.0.0.1",0),handler)
    thread=threading.Thread(target=server.serve_forever,daemon=True)
    thread.start()
    url=f"http://127.0.0.1:{server.server_port}"
    try:
        with urllib.request.urlopen(url+"/api/status") as resp:
            status=json.load(resp)
        assert set(status["decoders"])=={"greedy","beam","progressive","best_of_n"}
        result={"status":status,"lock_sha256":sha(LOCK),"tasks":{}}
        for task in ("names","msds"):
            predicted={}
            for p in sorted((EVAL/task).glob("*.jsonl.gz")):
                with gzip.open(p,"rt",encoding="utf-8") as fp:
                    for line in fp:
                        key,_,_,*pred=json.loads(line)
                        predicted[key]=dict(zip(METHODS,pred,strict=True))
            groups={}
            for m in METHODS:
                alg,n=method_args(m)
                items=[]
                for row in test_rows(task):
                    key=row["image"]
                    req=urllib.request.Request(url+"/api/recognize",data=Path(key).read_bytes(),headers={
                        "X-Signature-OCR":"1","X-OCR-Mode":"signature","X-OCR-Decode":alg,
                        "X-OCR-Num-Candidates":str(n),"Content-Type":"image/png"})
                    with urllib.request.urlopen(req,timeout=60) as resp:
                        body=json.load(resp)
                    assert body["decode"]==alg and body["mode"]=="signature"
                    cand=body.get("candidates",[])
                    if m!="greedy":
                        assert 1<=len(cand)<=5 and cand[0]["text"]==body["text"]
                        assert all(a["score"]>=b["score"] for a,b in zip(cand,cand[1:]))
                    trace=body.get("trace",[])
                    if m=="progressive" and body["text"]:
                        assert trace and all(s.get("prefixes") for s in trace)
                    items.append({"trace":trace,"image":key,"text":row["text"],"prediction":body["text"],"candidates":cand,
                                  "batch_prediction":predicted[key][m],"elapsed_ms":body["elapsed_ms"]})
                groups[m]={"n":len(items),"correct":sum(x["prediction"]==x["text"] for x in items),
                           "mismatches":sum(x["prediction"]!=x["batch_prediction"] for x in items),"rows":items}
            result["tasks"][task]=groups
        store(V4/"deployment/web.json",result)
        print("Web singleton vs official batch differences:",{t:{m:v["mismatches"] for m,v in g.items()}
                                                            for t,g in result["tasks"].items()})
    finally:
        server.shutdown()
        thread.join()
        server.server_close()
        handler.shutdown_worker()
if __name__=="__main__":
    main()

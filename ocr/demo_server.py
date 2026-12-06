"""Run the signature OCR browser interface on the PC's SSH loopback interface."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import io
import json
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError


ASSETS = Path(__file__).resolve().parent / "demo"
ROUTES = {"/": ("index.html", "text/html; charset=utf-8"),
          "/style.css": ("style.css", "text/css; charset=utf-8"),
          "/app.js": ("app.js", "text/javascript; charset=utf-8")}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 18_000_000


def read_image(raw):
    with Image.open(io.BytesIO(raw), formats=("PNG", "JPEG", "WEBP", "BMP")) as source:
        if source.width * source.height > MAX_PIXELS:
            raise ValueError("请将图像缩小至 1800 万像素以内。")
        image = ImageOps.exif_transpose(source).convert("RGBA")
    paper = Image.new("RGB", image.size, "white")
    paper.paste(image, mask=image.getchannel("A"))
    return paper


def handler_for(recognize, device, *, mode_predict=None, modes=("legacy",), default_mode="legacy", metadata=None, decode_predict=None,
                default_decode=None, default_n=16):
    # One persistent worker reuses the same CUDA stream and library handles across HTTP requests.
    worker = ThreadPoolExecutor(max_workers=1, thread_name_prefix="signature-inference")
    def run(image, mode, algorithm, n):
        if algorithm is not None:
            return decode_predict(image, mode, algorithm, n)
        return mode_predict(image,mode) if mode_predict is not None else recognize(image)

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status, data, mime):
            self.send_response(status)
            self.send_header("Content-Type", mime)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            self.wfile.write(data)

        def send_json(self, status, payload):
            self.respond(status, json.dumps(payload, ensure_ascii=False).encode(),
                         "application/json; charset=utf-8")

        def do_GET(self):
            path = self.path.split("?", 1)[0]
            if path == "/api/status":
                self.send_json(200, {"device":device, "modes":modes, "default_mode":default_mode, **(metadata or {})})
            elif path in ROUTES:
                name, mime = ROUTES[path]
                self.respond(200, (ASSETS / name).read_bytes(), mime)
            else:
                self.send_json(404, {"error": "地址无效。"})

        def do_POST(self):
            if self.path != "/api/recognize":
                return self.send_json(404, {"error": "地址无效。"})
            # This custom header restricts requests to the same-origin UI and local clients.
            if self.headers.get("X-Signature-OCR") != "1":
                return self.send_json(403, {"error": "请通过本地演示页面调用。"})
            try:
                size = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                size = 0
            if not 0 < size <= MAX_BYTES:
                return self.send_json(413, {"error": "图像需要在 8 MiB 以内。"})
            try:
                image = read_image(self.rfile.read(size))
            except (OSError, UnidentifiedImageError, Image.DecompressionBombError):
                return self.send_json(400, {"error": "无法读取图像，请上传 PNG、JPEG、WebP 或 BMP。"})
            except ValueError as error:
                return self.send_json(400, {"error": str(error)})
            mode = self.headers.get("X-OCR-Mode", default_mode)
            if mode not in modes:
                return self.send_json(400, {"error": "当前权重不支持此解码模式。"})
            algorithm = self.headers.get("X-OCR-Decode", (metadata or {}).get("mode_defaults", {}).get(mode, [default_decode, default_n])[0])
            if algorithm == "original":
                algorithm = default_decode
            if algorithm is not None and (decode_predict is None or algorithm not in (metadata or {}).get("decoders", ("greedy","beam","best_of_n"))):
                return self.send_json(400, {"error": "当前服务不支持所选解码算法。"})
            if algorithm is not None and mode == "legacy":
                mode = "general"
            try:
                n = int(self.headers.get("X-OCR-Num-Candidates", str((metadata or {}).get("mode_defaults", {}).get(mode, [default_decode, default_n])[1])))
                if not 1 <= n <= 64:
                    raise ValueError()
            except ValueError:
                return self.send_json(400, {"error": "候选数应为 1 至 64 之间的整数。"})
            if algorithm == "best_of_n" and (metadata or {}).get("allowed_n") and n not in metadata["allowed_n"]:
                return self.send_json(400, {"error":"V4 Best-of-N 的候选数应为 8 或 16。"})
            try:
                start = time.perf_counter()
                result = worker.submit(run,image,mode,algorithm,n).result()
                elapsed = round((time.perf_counter() - start) * 1000,2)
            except Exception:
                import traceback
                traceback.print_exc()
                return self.send_json(500, {"error": "模型推理失败，请查看 PC 上的服务日志。"})
            payload = dict(result) if isinstance(result, dict) else {"text": result}
            if algorithm is not None:
                payload.update(decode=algorithm, num_candidates=n)
            self.send_json(200, {**payload, "elapsed_ms": elapsed, "device": device, "mode": mode})

    Handler.shutdown_worker = staticmethod(worker.shutdown)
    return Handler


def make_handler(checkpoint, device, decode=None, num_candidates=None):
    import torch
    from infer import load_predictor, predict_image, predict_batch
    torch.set_num_threads(1)
    from sig_v4_1_release import components
    v4 = components(checkpoint)
    if v4:
        release, decoder = v4
        record = release.selected()
        origin = release.HYBRID if Path(checkpoint) in (Path("best_v4"), Path("best_v4_1")) else Path(checkpoint)
        p = decoder.load_decoder(origin, device=device, selection=record)
        choices = {m: release.defaults(record, m, decode, num_candidates) for m in ("general","signature")}
        algorithm,n = choices["signature"]
        def decode_v4(image, mode, algorithm, n):
            return decoder.decode_batch(p,[image],decode=algorithm,num_candidates=n,mode=mode,top_k=5)[0]
        meta = {"checkpoint_sha256":hashlib.sha256(origin.read_bytes()).hexdigest(),"stage":p.stage,"decoders":list(release.DECODERS),
                "default_decode":algorithm,"default_n":n,"mode_defaults":choices,"allowed_n":[8,16]}
        if Path(checkpoint) == Path("best_v4_1"):
            meta["decoding_release"] = "best_v4_1"
        return handler_for(None, device.upper(), modes=["general","signature"], default_mode="signature",
                           metadata=meta, decode_predict=decode_v4, default_decode=algorithm, default_n=n)
    winner=None
    if Path(checkpoint)==Path("best"):
        from sig_routing import validation_winner
        winner,checkpoint=validation_winner()
    from sig_v3_release import HYBRID, SELECTION, DECODERS, selected, defaults
    is_best_v3 = Path(checkpoint) == Path("best_v3")
    if is_best_v3:
        checkpoint = HYBRID
    # The V2 best alias and old checkpoint defaults keep their existing decoding behavior.
    explicit_v3 = is_best_v3 or decode is not None or num_candidates is not None
    if not explicit_v3:
        predictor = load_predictor(str(checkpoint), device=device)
        explicit_v3 = str(getattr(predictor,"stage","")).startswith("v3")
    new_predictor = None
    locked = selected() if explicit_v3 else None
    has_decoders = explicit_v3 or SELECTION.is_file()
    if explicit_v3:
        from sig_decoders import load_decoder
        new_predictor = load_decoder(checkpoint, device=device)
    def run_decode(image, mode, algorithm, n):
        nonlocal new_predictor
        from sig_decoders import decode_batch, load_decoder
        if new_predictor is None:
            new_predictor = load_decoder(checkpoint, device=device)
        return decode_batch(new_predictor,[image],decode=algorithm,num_candidates=n,
                            mode="general" if mode=="legacy" else mode,top_k=5)[0]
    algorithms = list(DECODERS) if has_decoders else []
    if explicit_v3:
        algorithm, n = defaults(locked, decode, num_candidates)
        meta = {"checkpoint_sha256": hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
                "stage": new_predictor.stage, "decoders": algorithms, "default_decode": algorithm,
                "default_n": n}
        return handler_for(None, device.upper(), modes=["general","signature"], default_mode="signature",
                           metadata=meta, decode_predict=run_decode, default_decode=algorithm, default_n=n)
    modes = ["general", "signature"]
    if hasattr(predictor, "stage"):
        enhanced = predictor
        default_mode = "signature"
    else:
        modes.insert(0,"legacy")
        default_mode = "legacy"
        enhanced = None
        if (ASSETS.parent/"artifacts/sig_v2/stage1_decode/selection.json").is_file():
            from infer_v2 import predictor_from_model
            model,chars,target = predictor
            enhanced = predictor_from_model(model,chars,target,"stage1")
        else:
            modes=["legacy"]
    if winner=="stage1":
        default_mode="signature"
    def run(image,mode):
        if mode=="legacy" and winner=="pretrained":
            return predict_batch(predictor,[image],baseline=True)[0]
        if mode=="legacy":
            return predict_image(predictor,image)
        return predict_image(enhanced,image,mode=mode)
    meta={"checkpoint_sha256":hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest(),
          "stage":winner or getattr(predictor,"stage","legacy"), "decoders":algorithms,
          "default_decode":None, "default_n":16}
    return handler_for(lambda image: run(image,default_mode),device.upper(),mode_predict=run,
                       modes=modes,default_mode=default_mode,metadata=meta,
                       decode_predict=run_decode if has_decoders else None)


def main():
    import torch

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, help="Model path or alias: best, best_v3, best_v4, best_v4_1")
    parser.add_argument("--decode", choices=["greedy","beam","progressive","best_of_n"])
    parser.add_argument("--num-candidates", type=int)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda"])
    args = parser.parse_args()
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    checkpoint = args.checkpoint or (Path("best_v4") if args.decode == "progressive" else Path("best_v3") if args.decode or args.num_candidates is not None
                                      else Path("artifacts/model.pt"))
    handler = make_handler(checkpoint,device,args.decode,args.num_candidates)
    server = ThreadingHTTPServer(("127.0.0.1", args.port), handler)
    print(f"OCR server ready at http://127.0.0.1:{args.port} ({device})", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        handler.shutdown_worker()


if __name__ == "__main__":
    main()

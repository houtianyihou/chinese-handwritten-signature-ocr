"""Verify actual Chromium DOM results, passive network bodies, sealed MSDS predictions and media."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[1]
V3 = ROOT / "artifacts/sig_v3"
SAMPLE = "data/msds_public_figure/crops/paper_fig3_row1_session1_genuine.png"
INPUT_SHA = "41ef411a5c19c64cbb6a271c203a928f87ee85a8204f7f4812699ca4cb79a2be"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_text())


def command(*args):
    return subprocess.run(args, check=True, capture_output=True).stdout


def verify(image):
    lock = V3 / "protocol/evaluation_lock.json"
    receipt = V3 / "test/msds/000000.json"
    rows = V3 / "test/msds/000000.jsonl.gz"
    sealed = read(receipt)
    assert sealed["lock_sha256"] == sha(lock) and sealed["predictions_sha256"] == sha(rows)
    assert sealed["images"] == 17
    with gzip.open(rows, "rt", encoding="utf-8") as source:
        public = [json.loads(line) for line in source]
    sample = [r for r in public if r[0] == SAMPLE]
    assert len(sample) == 1 and sample[0][2] == "张鹏"
    expected = dict(zip(("greedy", "beam", "best_of_8", "best_of_16"), sample[0][3:], strict=True))
    folder = V3 / "deployment"
    path = folder / "browser.json"
    video = folder / "browser.mp4"
    shot = folder / "browser.png"
    actual = read(path)
    assert (
        actual["mode"] == "signature"
        and actual["source"] == "msds"
        and actual["reference"] == sample[0][2]
    )
    assert (
        actual["stage"] == "v3_stage4"
        and actual["checkpoint_sha256"] == read(lock)["checkpoint_sha256"]
    )
    assert (
        actual["image_sha256"] == sha(image) == INPUT_SHA
        and actual["image"] == image.name == Path(SAMPLE).name
    )
    assert [s["decode"] for s in actual["decoding_steps"]] == ["greedy", "beam", "best_of_n"]
    for method, step in zip(
        ("greedy", "beam", "best_of_16"), actual["decoding_steps"], strict=True
    ):
        body = step["http_response"]
        assert step["matches_web"] and step["http_status"] == 200
        assert body["decode"] == step["decode"] and body["mode"] == "signature"
        assert (
            body["text"] == step["text"] == expected[method]
            and body["elapsed_ms"] == step["elapsed_ms"]
        )
        if method == "best_of_16":
            assert body["num_candidates"] == 16
        candidates = body["candidates"]
        assert len(candidates) <= 5 and all(
            a["score"] >= b["score"] for a, b in zip(candidates, candidates[1:])
        )
        if method == "greedy":
            assert not candidates
        else:
            assert candidates and candidates[0]["text"] == body["text"]
        assert len(step["candidates"]) == min(3, len(candidates))
        for (text, score), raw in zip(step["candidates"], candidates):
            assert (
                text == (raw["text"] or "（空串）")
                and abs(float(score) - raw["score"]) <= 0.000500001
            )
    assert actual["prediction"] == expected["best_of_16"]
    metadata = json.loads(
        command(
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,width,height,pix_fmt,r_frame_rate,nb_frames:format=duration",
            "-of",
            "json",
            str(video),
        )
    )
    stream = metadata["streams"][0]
    assert (
        stream["codec_name"] == "h264"
        and [stream["width"], stream["height"]] == actual["frame_size"]
    )
    assert (
        stream["r_frame_rate"] == "24/1"
        and abs(float(metadata["format"]["duration"]) - actual["duration_seconds"]) < 0.05
    )
    command("ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-")
    if not shot.exists():
        command(
            "ffmpeg", "-v", "error", "-sseof", "-2", "-i", str(video), "-frames:v", "1", str(shot)
        )
    # Compare pixel data independently from the PNG container and its encoder metadata.
    movie_pixels = command(
        "ffmpeg",
        "-v",
        "error",
        "-sseof",
        "-2",
        "-i",
        str(video),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    )
    shot_pixels = command(
        "ffmpeg",
        "-v",
        "error",
        "-i",
        str(shot),
        "-frames:v",
        "1",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-",
    )
    assert (
        movie_pixels == shot_pixels and len(shot_pixels) == 3 * stream["width"] * stream["height"]
    )
    actual.update(
        sample_id=Path(SAMPLE).stem,
        sample_path=SAMPLE,
        lock_sha256=sha(lock),
        sealed_msds_receipt_sha256=sha(receipt),
        sealed_msds_predictions_sha256=sha(rows),
        matches_web=True,
        matches_sealed_batch=True,
        sealed_texts=expected,
        sha256_video=sha(video),
        sha256_screenshot=sha(shot),
        video_stream=stream,
        screenshot_seconds_before_end=2,
        decoded_all_frames=True,
    )
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(actual, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)
    print("Browser, network, sealed predictions and media verified:", path)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, default=ROOT / SAMPLE)
    verify(parser.parse_args().image)

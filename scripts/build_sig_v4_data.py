"""Regenerate writer-matched V4 training names from independent given-character frequencies."""
import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import accumulate
import json
from multiprocessing import get_context
from pathlib import Path
import struct

from PIL import Image

from build_sig_v3_data import validation_text
from sig_v2_glyphs import Glyphs, WRITERS, combine, index_records, load_roster, rng_for, save_json, sha_path, vocab
from sig_v3_names import inventory
from sig_v3_render import render_word

DATA = Path("data/sig_v4")
ART = Path("artifacts/sig_v4")
V3_ART = Path("artifacts/sig_v3")
V3 = Path("data/sig_v3")
DOMAIN = "train_signatures"
FREQ = Path("configs/sig_v4/given_character_frequency.json")
SEED = 20261204
UNIFORM = .20
EXPONENT = .70
STATE = {}


def given_sampler(characters, frequency):
    """Uniform floor plus tempered counts, renormalized over this writer's available letters."""
    weights = [(frequency.get(c, 0) + 1)**EXPONENT for c in characters]
    cum = list(accumulate(weights))

    def sample(rng):
        if rng.random() < UNIFORM:
            return rng.choice(characters)
        return rng.choices(characters, cum_weights=cum, k=1)[0]
    return sample


def pick_label(row, draw, forced, used, rng):
    if row["kind"] == "wide_single":
        return row["text"]
    surname = row["surname"]
    k = len(row["text"]) - len(surname)
    for _ in range(5000):
        chars = [draw(rng) for _ in range(k)]
        if forced:
            chars[rng.randrange(k)] = forced
        text = surname + "".join(chars)
        if text not in used and not validation_text(text):
            used.add(text)
            return text
    raise RuntimeError(f"No available label for {row['writer']}, surname {surname}, given length {k}")


def build_writer(writer):
    meta = STATE["train"][writer]
    records = index_records(meta, STATE["vocab"])
    glyphs = Glyphs(meta, records)
    chars = sorted(set(records) & STATE["given"])
    draw = given_sampler(chars, STATE["counts"])
    rows = STATE["rows"][writer]
    rng = rng_for(SEED, "name", writer)
    renderer = rng_for(SEED, "geometry", writer)
    eligible = [i for i, r in enumerate(rows) if r["kind"] == "name" and len(r["text"]) - len(r["surname"]) == 2]
    forced = STATE["force"].get(writer, [])
    slots = dict(zip(rng.sample(eligible, len(forced)), forced, strict=True))
    base = DATA / "images" / DOMAIN / meta["version"] / writer
    base.mkdir(parents=True, exist_ok=True)
    shard = DATA / "shards" / DOMAIN / (writer + ".jsonl")
    shard.parent.mkdir(parents=True, exist_ok=True)
    part = shard.with_suffix(".part")
    given_counts = Counter()
    used = set()
    offsets_checked = 0
    with part.open("w", encoding="utf-8") as fp:
        for i, r in enumerate(rows):
            assert (r["writer"], r["source_member"], r["source_archive"]) == (writer, meta["source_member"], meta["source_archive"])
            label = pick_label(r, draw, slots.get(i), used, rng)
            image, offsets, geom = render_word(label, glyphs, renderer, r["layout"])
            if r["kind"] == "name":
                given_counts.update(label[len(r["surname"]):])
            target = base / f"{i:04d}.png"
            image.save(target, compress_level=1)
            # Re-read each source GNT header directly from this writer's official training member.
            for off, c in zip(offsets, label, strict=True):
                n, code, width, height = struct.unpack_from("<I2sHH", glyphs.data, off)
                assert n == 10 + width * height and width > 0 and height > 0 and code.rstrip(b"\0").decode("gbk") == c
            offsets_checked += len(label)
            with Image.open(target) as f:
                assert f.size == image.size and f.mode == "L" and f.format == "PNG" and f.getextrema()[0] < 245
            row = {k: r[k] for k in ("writer","version","split","source_archive","source_member","surname","kind","first_source")}
            row.update(image=str(target), text=label, width=image.width, height=image.height, offsets=offsets,
                       forced_coverage_char=slots.get(i), **geom)
            fp.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    part.replace(shard)
    glyphs.crop.cache_clear()
    return len(rows), offsets_checked, given_counts


def get_slots(rows, authors, repertoire):
    """Reserve one independently chosen two-character given-name slot for each of the 3,880 characters."""
    owners = defaultdict(set)
    for (_, c), writers in authors.items():
        if c in repertoire:
            owners[c].update(writers)
    assignments = defaultdict(list)
    capacities = {w: sum(r["kind"] == "name" and len(r["text"])-len(r["surname"]) == 2 for r in rr) for w, rr in rows.items()}
    for c in sorted(repertoire, key=lambda c: (len(owners[c]), c)):
        eligible = sorted(w for w in owners[c] if len(assignments[w]) < capacities[w])
        owner = rng_for(SEED, "coverage", c).choice(eligible)
        assignments[owner].append(c)
    return assignments


def write_prior(frequencies):
    v3_prior = V3_ART / "priors_from_train.json"
    p = json.loads(v3_prior.read_text())
    p["base_ctc_lm_prior"] = {"path": str(v3_prior), "sha256": sha_path(v3_prior)}
    p["given_frequency"] = frequencies
    p["given_frequency_source"] = {"file": str(FREQ), "sha256": sha_path(FREQ),
        "dataset": "ChineseNames 2025.8, givenname", "license": "GPL-3", "field": "n.male+n.female"}
    p["synthesis_weighting"] = {"uniform_mixture": UNIFORM, "count_exponent": EXPONENT, "count_pseudocount": 1}
    save_json(ART / "priors_from_train.json", p)


def read_manifest(path):
    with path.open(encoding="utf-8") as f:
        for line in f:
            yield json.loads(line)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    out = ART / "data"
    out.mkdir(parents=True, exist_ok=True)
    DATA.mkdir(parents=True, exist_ok=True)
    if (DATA / "TRAIN_READY").exists():
        raise FileExistsError("A completed V4 signature set already exists; choose a fresh project copy to regenerate")
    train, _ = load_roster("train")
    authors = {w:r["split"] for w,r in json.loads(WRITERS.read_text()).items()}
    assert {w for w,v in authors.items() if v == "train"} == set(train)
    repertoire = set(json.loads((V3_ART / "data/name_repertoires.json").read_text())["given"])
    assert len(repertoire) == 3880
    frequency_doc = json.loads(FREQ.read_text())
    freq = frequency_doc["character_counts"]
    write_prior(freq)
    original = defaultdict(list)
    old_given = Counter()
    for r in read_manifest(V3 / (DOMAIN + ".jsonl")):
        assert r["split"] == "train" and r["writer"] in train
        original[r["writer"]].append(r)
        if r["kind"] == "name":
            old_given.update(r["text"][len(r["surname"]):])
    assert set(original) == set(train)
    _, by_char = inventory(train)
    force = get_slots(original, by_char, repertoire)
    STATE.update(train=train, rows=original, force=force, given=repertoire, counts=freq, vocab=vocab())
    counts = Counter()
    num_rows = offsets = 0
    with ProcessPoolExecutor(args.workers, mp_context=get_context("fork")) as pool:
        for i, (n, off, cnt) in enumerate(pool.map(build_writer, sorted(train)), 1):
            num_rows += n
            offsets += off
            counts.update(cnt)
            if i % 100 == 0:
                print("Training authors completed:", i, flush=True)
    path = combine(DATA, DOMAIN, train)
    observed = Counter()
    splits = Counter()
    layouts = Counter()
    kinds = Counter()
    lengths = Counter()
    given_checks = Counter()
    texts = set()
    image_paths = set()
    covered_writers = set()
    for r in read_manifest(path):
        w, t, img = r["writer"], r["text"], r["image"]
        assert w in train and img not in image_paths and r["split"] == "train"
        assert Path(img).parent == DATA / "images" / DOMAIN / r["version"] / w
        image_paths.add(img)
        covered_writers.add(w)
        splits[r["version"]] += 1
        layouts[r["layout"]] += 1
        kinds[r["kind"]] += 1
        lengths[len(t)] += 1
        if r["kind"] == "name":
            assert not validation_text(t)
            texts.add(t)
            observed.update(t[len(r["surname"]):])
        if r["forced_coverage_char"]:
            assert r["forced_coverage_char"] in t[len(r["surname"]):]
            given_checks[r["forced_coverage_char"]] += 1
    val_names = list(read_manifest(V3 / "val_names.jsonl"))
    val = {r["text"] for r in val_names}
    assert len(val_names) == 800 and {r["writer"] for r in val_names} == {w for w,v in authors.items() if v == "val"}
    assert val.isdisjoint(texts) and covered_writers == set(train)
    assert observed == counts and set(observed) == repertoire and sum(given_checks.values()) == len(given_checks) == 3880
    assert num_rows == len(image_paths) == 90000 and kinds == {"name":88200,"wide_single":1800}
    assert layouts == {"compact":18000,"normal":45000,"wide":27000}
    stats = {c: {"public_count":freq.get(c,0), "v3_given_positions":old_given[c],"v4_given_positions":observed[c]}
             for c in sorted(repertoire)}
    save_json(out / "given_position_counts.json", stats)
    covered = {x for x in repertoire if x in freq}
    audit = {"seed":SEED,"generation":"V3 training surname, layout class, given length, author and single-control label fixed; new same-writer glyph composition",
             "train_manifest":str(path),"manifest_sha256":sha_path(path),"rows":num_rows,"writers":len(covered_writers),"versions":splits,
             "kinds":kinds,"lengths":lengths,"layouts":layouts,"pngs_checked":len(image_paths),"official_train_gnt_character_offsets_checked":offsets,
             "writer_split_counts":dict(Counter(authors.values())),"writer_overlap_train_val_or_test":0, "validation_names":len(val_names),
             "distinct_train_name_strings":len(texts),"distinct_val_name_strings":len(val),"name_text_overlap_train_val":0,
             "test_labels_images_or_archives_read":[],"source_hashes":{str(p):sha_path(p) for p in
                (FREQ, V3/"train_signatures.jsonl", V3/"val_names.jsonl", V3/"train_phrases.jsonl", V3/"train_chars_and_shorts.jsonl", V3_ART/"data/name_repertoires.json", ART/"priors_from_train.json")},
             "name_frequency_source":{k:v for k,v in frequency_doc.items() if k!="character_counts"},
             "given_repertoire":len(repertoire), "weighted_given_source_classes":len(freq), "observed_given_classes":len(observed),
             "coverage_anchor_count":3880, "weighted_draw":{"uniform_mixture":UNIFORM,"power_mixture":1-UNIFORM,"exponent":EXPONENT,"pseudocount":1,
                  "description":"Conditional on this writer's glyphs; one pinned location per supported character and full-name disjointness rejection."},
             "given_positions":sum(observed.values()),"source_present_classes":len(covered),"source_absent_classes":len(repertoire-covered),
             "source_present_v4_positions":sum(observed[c] for c in covered),"source_present_v3_positions":sum(old_given[c] for c in covered),
             "given_counts_path":str(out/"given_position_counts.json"),"prompt_diagnostics":{c:stats[c] for c in "鹏鸭鸠"}}
    save_json(out / "train_receipt.json", audit)
    (DATA / "TRAIN_READY").write_text(audit["manifest_sha256"] + "\n", encoding="utf-8")
    print(json.dumps(audit, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()

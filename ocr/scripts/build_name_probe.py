"""Build a reproducible, held-out benchmark of composited handwritten names.

Run from the project root after HWDB preparation. Candidate crops use only pixels,
transcriptions and writer IDs. Review the generated contact sheet before scoring.
"""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


SURNAMES = set("丁万于马文王石田叶朱任江许何张陈李杨林吴郑周赵沈高方白安常向金陶季夏尚华雷孟罗严陆路苏余胡黄徐孙刘宋唐曾董潘郭范史贺袁包龙邓卢曲庄武易阮温钟凌洪来时连成章梅施齐岳殷蓝柳尤井康童闻甘计伍关乐边谷简左米苗党薄牛游全车毛汤盛席艾东鲁屈穆寇付代申习古舒谈纪管解封种景荣房台练卫步宁辛单明")
GIVEN = set("一亦之予子文天心平玉生立世民华明光云山川星学雨春秋书言嘉安和清志海宁佳君思元宇飞阳东青凡可乐晨新瑞林竹雪真美正国建英红若长永良知行开泰欣远成礼家友中大伟南月石白朝晓望敏广小源德秀松岩珍义茂兴素福章润荣顺锦久依夏景泉原克强冬前翔羽诗城西田佩珠树宝静方杰芳")

def stable_order(*parts):
    key = '|'.join(map(str, parts)).encode()
    return hashlib.sha256(key).hexdigest()

def read_jsonl(path):
    with path.open(encoding='utf-8') as stream:
        return [json.loads(line) for line in stream if line.strip()]

def get_glyphs(row, root):
    text = row['text']
    if len(text) < 4:
        return []
    image = Image.open(root / row['image']).convert('L')
    ink = np.asarray(image) < 205
    ys, xs = np.nonzero(ink)
    if len(xs) == 0:
        return []
    left, right = xs.min(), xs.max() + 1
    cols = ink.any(0)[left:right]
    gaps = np.flatnonzero(np.diff(np.r_[False, ~cols, False])).reshape(-1, 2)
    pitch = (right - left) / len(text)
    def midpoint(gap):
        return (int(gap[0]) + int(gap[1])) / 2
    candidates = []
    # For the two ends the reference index is known without segmenting the
    # interior, even when there are touching characters elsewhere on the line.
    for index, expected in [(0, pitch), (len(text) - 1, right - left - pitch)]:
        close = [g for g in gaps if abs(midpoint(g) - expected) <= .26 * pitch and
                 g[1] - g[0] >= max(2, .08 * pitch)]
        if close:
            cut = left + round(midpoint(max(close, key=lambda g: g[1] - g[0])))
            x, end = (left, cut) if index == 0 else (cut, right)
            candidates.append((index, x, end, 0))
    if len(gaps) >= len(text) - 1:
        widest = sorted(gaps, key=lambda ab: int(ab[1] - ab[0]), reverse=True)[:len(text) - 1]
        if min(b - a for a, b in widest) >= max(1, pitch * .055):
            boundaries = [left] + [left + int(midpoint(g)) for g in
                                   sorted(widest, key=lambda ab: ab[0])] + [right]
            spans = np.diff(boundaries)
            hs = [i for i, c in enumerate(text) if '一' <= c <= '鿿']
            if hs and all(.43 * pitch <= spans[i] <= 1.65 * pitch for i in hs):
                for i in range(1, len(text)-1):
                    candidates.append((i, boundaries[i], boundaries[i+1],
                                       min(i, len(text)-1-i)))
    result = []
    for index, x, end, edge_distance in candidates:
        char = text[index]
        if char not in SURNAMES and char not in GIVEN:
            continue
        x, end = int(x), int(end)
        gy, gx = np.nonzero(ink[:, x:end])
        if len(gx) < 10:
            continue
        box = [x + int(gx.min()), int(gy.min()), x + int(gx.max()) + 1, int(gy.max()) + 1]
        aspect = (box[2] - box[0]) / (box[3] - box[1])
        if not .35 <= aspect <= 1.9:
            continue
        rank = (edge_distance, stable_order(row['image'], index))
        result.append((rank, {'char': char, 'image': row['image'], 'index': index, 'box': box}))
    return result

def build(root, out, per_version, manifest):
    writers = defaultdict(lambda: defaultdict(list))
    for row in read_jsonl(root / manifest):
        writers[str(row['version'])][str(row['writer'])].append(row)
    rows = []
    for version, groups in sorted(writers.items()):
        # Fix the author subset before evaluating glyph availability or the OCR.
        chosen = sorted(groups, key=lambda w: stable_order('writer', version, w))[:per_version]
        for writer in chosen:
            best = {}
            for row in groups[writer]:
                for rank, rec in get_glyphs(row, root):
                    if rec['char'] not in best or rank < best[rec['char']][0]:
                        best[rec['char']] = rank, rec
            surnames, given = set(best) & SURNAMES, set(best) & GIVEN
            if not surnames:
                continue
            for length in [2, 3, 4]:
                def order(chars):
                    return sorted(chars, key=lambda c: stable_order('name', version, writer, length, c))
                surname = order(surnames)[0]
                selected = [surname] + order(given - {surname})[:length - 1]
                if len(selected) != length:
                    continue
                glyphs = [best[ch][1] for ch in selected]
                ident = f'{version}-{writer}-{length}'
                image_path = out / (ident + '.png')
                parts = []
                for glyph in glyphs:
                    with Image.open(root / glyph['image']) as source:
                        piece = source.convert('L').crop(glyph['box'])
                    parts.append(piece)
                height = int(np.median([p.height for p in parts]))
                height = max(32, height)
                # Match the writer's typical size while retaining each character's proportions.
                scaled = [p.resize((max(1, round(height * p.width / p.height)), height),
                          Image.Resampling.LANCZOS) for p in parts]
                gap = max(2, round(height * .1))
                canvas = Image.new('L', (sum(p.width for p in scaled) + gap * (length + 1),
                                          height + gap * 2), 255)
                x = gap
                for piece in scaled:
                    canvas.paste(piece, (x, gap))
                    x += piece.width + gap
                canvas.save(image_path)
                rows.append({'id': ident, 'image': image_path.relative_to(root).as_posix(),
                             'text': ''.join(selected), 'writer': writer, 'version': version,
                             'glyphs': glyphs})
    return rows

def contact(rows, root, path, font_path):
    cols, cw, ch = 5, 208, 100
    sheet = Image.new('RGB', (cols*cw, max(1, (len(rows)+cols-1)//cols)*ch), 'white')
    draw = ImageDraw.Draw(sheet)
    font = ImageFont.truetype(str(font_path), 16)
    for i, row in enumerate(rows):
        x, y = (i % cols)*cw, (i // cols)*ch
        with Image.open(root / row['image']) as im:
            im.thumbnail((cw-12, 62))
            sheet.paste(im, (x+5, y+3))
        draw.text((x+3, y+68), row['id']+'  '+row['text'], font=font, fill='black')
        draw.line((x, y+ch-1, x+cw, y+ch-1), fill='#cccccc')
    sheet.save(path)

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path.cwd())
    parser.add_argument('--out', type=Path, default=Path('data/name_probe'))
    parser.add_argument('--writers-per-version', type=int, default=8)
    parser.add_argument('--manifest', type=Path, default=Path('data/processed/test.jsonl'))
    parser.add_argument('--font', type=Path, help='Chinese TTF/TTC for visual audit')
    parser.add_argument('--exclusions', type=Path, help='JSON mapping of excluded ID to visual-review reason')
    args = parser.parse_args()
    root = args.root.resolve()
    out = root / args.out
    out.mkdir(parents=True, exist_ok=True)
    rows = build(root, out, args.writers_per_version, args.manifest)
    rejected = json.loads(args.exclusions.read_text()) if args.exclusions else {}
    missing = set(rejected) - {r['id'] for r in rows}
    if missing:
        raise ValueError(f'Unknown exclusion IDs: {missing}')
    accepted = [r for r in rows if r['id'] not in rejected]
    for filename, group in [('candidates.jsonl', rows), ('test.jsonl', accepted)]:
        (out/filename).write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in group))
    if args.font:
        contact(rows, root, out/'audit.png', args.font)
    print(f'{len(rows)} candidates, {len(accepted)} accepted, {len({r["writer"] for r in accepted})} writers')

if __name__ == '__main__':
    main()

"""Collect one fixed real text line and illustrative name examples for the report."""
import json
from pathlib import Path
import shutil


def read(path):
    return [json.loads(s) for s in path.read_text(encoding='utf-8').splitlines()]

def main():
    folder = Path('artifacts')
    out = folder/'report_examples'
    out.mkdir(exist_ok=True)
    test = read(folder/'test_predictions.jsonl')
    public = next(r for r in test if r['version']=='2.0' and r['page']=='013-P19' and r['line']==12)
    names = sorted(read(folder/'name_predictions.jsonl'), key=lambda r: r['id'])
    examples = [('public', public)]
    for key, matches in [('correct', True),('error', False)]:
        record = next((r for r in names if (r['adapted'] == r['text']) == matches), None)
        if record:
            examples.append((key, record))
    info = {}
    for tag, row in examples:
        shutil.copyfile(row['image'], out/(tag+'.png'))
        info[tag] = {k: row[k] for k in ('text','adapted','baseline','image','writer','version')}
    (out/'examples.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    print(json.dumps(info,ensure_ascii=False))

if __name__ == '__main__':
    main()

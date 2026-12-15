"""Check CPU image features and summarize batch totals from measurements.csv."""
import csv
import statistics
import sys
from collections import defaultdict
from pathlib import Path


def analyze(path):
    hashes = {}
    groups = defaultdict(dict)
    paired = defaultdict(list)
    with Path(path).open(encoding='utf-8') as f:
        for r in csv.DictReader(f):
            pic = r['case']
            key = (r['binary'], int(r['threads']))
            identity = (r['sha256'], int(r['tokens']), int(r['nx']), int(r['ny']))
            if hashes.setdefault(pic, identity) != identity:
                raise ValueError(f'Feature mismatch for {pic} in {key}')
            if r['suite'] == 'batch':
                if pic in groups[key]:
                    raise ValueError(f'Duplicate measurement for {pic} in {key}')
                groups[key][pic] = float(r['seconds'])
            elif r['suite'] == 'paired':
                paired[pic, key].append(float(r['seconds']))
    if set(groups) != {('stock', 8), ('optimized', 8), ('optimized', 12)}:
        raise ValueError('Missing or unexpected batch group')
    for key, times in groups.items():
        if set(times) != {f's{i:02}' for i in range(11)}:
            raise ValueError(f'Incomplete batch for {key}')
    for (pic, key), values in sorted(paired.items()):
        print(pic, key, 'median seconds', statistics.median(values))
    print(len(hashes), 'distinct synthetic inputs, matching feature hashes')
    return {k: round(sum(v.values()), 3) for k, v in groups.items()}


if __name__ == '__main__':
    source = sys.argv[1] if len(sys.argv) > 1 else Path(__file__).with_name('measurements.csv')
    for key, total in analyze(source).items():
        print(key, total, 'seconds')

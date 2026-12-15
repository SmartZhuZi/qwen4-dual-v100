"""Recompute headline measurements from the public CSVs. No GPU required."""
import csv
import json
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def rows(name):
    with (ROOT / 'data' / (name + '.csv')).open(encoding='utf-8') as f:
        return list(csv.DictReader(f))


def subset(records, key, value):
    return [r for r in records if r[key] == value]


def score(records):
    return f"{sum(r['pass'] == 'True' for r in records)}/{len(records)}"


def main():
    print('group   raw    excluding ledger0   stream tok/s   total seconds')
    cases = None
    for group in ['Q4', 'Q5', 'Q8']:
        group_rows = subset(rows('quant'), 'group', group)
        ids = [r['case'] for r in group_rows]
        assert len(set(ids)) == len(ids) == 54 and (cases is None or ids == cases)
        cases = ids
        wall = sum(float(r['wall_s']) for r in group_rows)
        # First-to-last stream intervals were rounded separately in the logs.
        # Reconstruct from each row's published (rounded) streaming speed.
        tokens = [int(r['output']) - 1 for r in group_rows]
        elapsed = sum(n / float(r['stream_tps']) for n, r in zip(tokens, group_rows))
        valid = [r for r in group_rows if r['case'] != 'ledger0']
        print(group, score(group_rows), score(valid), round(sum(tokens) / elapsed, 2),
              round(wall, 3), sep='     ')

    for file, field, groups in [('live', 'stage', ('before', 'after')),
                                ('power', 'watt', ('300', '250'))]:
        for group in groups:
            a = subset(rows(file), field, group)
            cold = [r for r in a if int(r['reused']) == 0 and 14900 < int(r['input']) < 15500]
            assert len(cold) == 3
            assert all(int(r['fresh']) + int(r['reused']) == int(r['input']) for r in a)
            print(file, group, '15K cold median tok/s',
                  median(float(r['prefill_tps']) for r in cold))

    assert set(json.loads((ROOT / 'configs/sweep.json').read_text())) == {
        r['variant'] for r in rows('sweep')}
    print('run, peak core temperatures, FLIT increments, Replay increments')
    for run in ['D', 'E-before', 'E-remount', 'E-relocated', 'inference-250W']:
        a = rows('telemetry/' + run)
        def delta(suffix):
            return sum(int(a[-1][k]) - int(a[0][k]) for k in a[0] if k.endswith(suffix))
        print(run, [max(int(x[f'GPU{i}_C']) for x in a) for i in range(2)],
              delta('_FLIT'), delta('_Replay'))
        if run != 'inference-250W':
            last = rows('telemetry/' + run + '-transfer')[-1]
            size = int(last['bytes_each_direction'])
            assert size == int(last['rounds']) * 2**28
            assert abs(2 * size / float(last['seconds']) / 1e9 - float(last['total_GBs'])) < 0.001
            print('  verified payload TB / aggregate GB/s', round(2*size/1e12, 3), last['total_GBs'])


if __name__ == '__main__':
    main()

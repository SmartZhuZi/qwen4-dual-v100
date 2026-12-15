import json
import unittest
from pathlib import Path
from tools.probe import PRESETS, correct, needle, request_body
from tools.report import ROOT, rows, score, subset


class PublicResults(unittest.TestCase):
    def test_retrieval(self):
        for size in PRESETS:
            case = needle(size)
            for key, code in case['expected'].items():
                self.assertEqual(case['prompt'].count(key + '。最终回执=' + code), 1)
            body = request_body(case, 'example')
            self.assertEqual(body['temperature'], 0)
            self.assertEqual(body['seed'], 27)
            self.assertEqual(len(body['messages']), 2)

    def test_scoring(self):
        self.assertTrue(correct('```json\n{"n": 1}\n```', {'n': 1}))
        self.assertFalse(correct('{"n":true}', {'n': 1}))
        self.assertFalse(correct('{"n":', {'n': 1}))
        fixtures = json.loads((ROOT / 'data/synthetic.json').read_text())
        self.assertEqual(len(fixtures), 48)
        self.assertEqual(sum('expected' in x for x in fixtures), 43)
        self.assertEqual([x['name'] for x in fixtures if 'excluded' in x], ['ledger0'])

    def test_data(self):
        for group, expected in [('Q4', '52/54'), ('Q5', '53/54'), ('Q8', '52/54')]:
            self.assertEqual(score(subset(rows('quant'), 'group', group)), expected)
        samples = rows('telemetry/inference-250W')
        self.assertEqual({r['GPU0_4_FLIT'] for r in samples}, {'19'})
        self.assertEqual({r['GPU1_4_FLIT'] for r in samples}, {'0'})
        self.assertEqual([int(r['input']) for r in rows('context')], [498531, 1017660])

    def test_profiles(self):
        for name in ['peer', 'split']:
            c = json.loads((ROOT / f'configs/q5-{name}.json').read_text())
            args = c['args']
            self.assertEqual(args[args.index('--max-context') + 1], '1048576')
            self.assertEqual(args[args.index('--short-read') + 1], '256')
            self.assertEqual('--peer-device' in args, name == 'peer')
            self.assertEqual(c.get('layer_split'), '21' if name == 'split' else None)

    def test_relative_links(self):
        import re
        for doc in ROOT.rglob('*.md'):
            for target in re.findall(r'\]\(([^)]+)\)', doc.read_text()):
                if target.startswith('#'):
                    self.assertIn(f'<a id="{target[1:]}"></a>', doc.read_text(), target)
                elif not target.startswith('https://'):
                    self.assertTrue((doc.parent / target).exists(), target)


if __name__ == '__main__':
    unittest.main()

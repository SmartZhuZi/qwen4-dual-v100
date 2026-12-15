from contextlib import redirect_stdout
from pathlib import Path
import io
import tempfile
import unittest

from vision.analyze import analyze
from vision.roofline import operations

CSV = Path(__file__).resolve().parents[1] / 'vision/measurements.csv'


class Vision(unittest.TestCase):
    def test_batch(self):
        with redirect_stdout(io.StringIO()):
            totals = analyze(CSV)
        self.assertEqual(totals, {('stock', 8): 89.963, ('optimized', 8): 67.486,
                                  ('optimized', 12): 57.274})
        self.assertAlmostEqual(operations(1024) / 1e12, 5.524905, places=5)

    def test_mismatch(self):
        lines = CSV.read_text().splitlines()
        lines[1] = lines[1].rsplit(',', 1)[0] + ',' + '0' * 64
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'altered.csv'
            path.write_text('\n'.join(lines))
            with self.assertRaisesRegex(ValueError, 'Feature mismatch'):
                analyze(path)

"""Recompute reported throughput and check consistency using the public CSVs."""
import csv
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "decode" / "tp"


def read(name):
    with (ROOT / name).open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


class DecodeResults(unittest.TestCase):
    def test_seven_runs(self):
        cases = read("results.csv")
        self.assertEqual(len(cases), 392)
        summary = {(r["arm"], r["group"]): r for r in read("summary.csv")}
        gate = {r["arm"]: r for r in read("gate.csv")}
        base = [r for r in cases if r["arm"] == "Afullcaplong"]
        self.assertEqual(len(set(r["case"] for r in base)), 56)
        for tag in "ACHTEGX":
            arm = tag + "fullcaplong"
            rows = [r for r in cases if r["arm"] == arm]
            with self.subTest(arm=arm):
                for key in ("case", "prompt", "tokens", "passed"):
                    self.assertEqual([r[key] for r in rows], [r[key] for r in base])
                for r in rows:
                    for key in ("content", "tool_calls", "reasoning_hash", "usage", "finish"):
                        self.assertEqual(r[key + "_same"], "True")
                self.assertEqual([r["case"] for r in rows if r["passed"] != "True"], ["ledger0"])
                for group, end in [("graded", 54), ("all", 56)]:
                    record = summary[arm, group]
                    tokens = sum(int(r["tokens"]) for r in rows[:end])
                    ms = sum(int(r["ms"]) for r in rows[:end])
                    self.assertEqual((tokens, ms), (int(record["tokens"]), int(record["ms"])))
                    self.assertEqual(round(tokens * 1000 / ms, 3), float(record["tps"]))
                    if tag != "A":
                        base_ms = sum(int(r["ms"]) for r in base[:end])
                        pct = round(100 * (base_ms / ms - 1), 3)
                        self.assertEqual(pct, float(gate[arm][group + "_gain_pct"]))
                        self.assertLess(pct, 40)
                        self.assertEqual(gate[arm]["meets_target"], "False")

"""Optimistic roof for the dense FP32 FMA algorithm, not a universal lower bound."""
import csv
from pathlib import Path

def operations(tokens):
    n = 4 * tokens
    width, hidden, layers = 1152, 4304, 27
    linear = 2 * n * (4 * width**2 + 2 * width * hidden)
    attention = 4 * n**2 * width
    patch = 2 * n * 768 * width
    merger = 2 * tokens * (4608**2 + 4608*2048)
    return layers * (linear + attention) + patch + merger

if __name__ == '__main__':
    with Path(__file__).with_name('measurements.csv').open(encoding='utf-8-sig') as f:
        cases = [row for row in list(csv.reader(f))[1:] if row[:2] == ['batch', 'stock']]
    assert len(cases) == 11
    ops = sum(operations(int(row[4])) for row in cases)
    seconds = sum(float(row[7]) for row in cases)
    ceiling = 10 * 4.6e9 * 2 * 8 * 2
    print(f'FP32 matrix work: {ops/1e12:.3f} TFLOP')
    print(f'Full-host ideal rate: {ceiling/1e12:.3f} TFLOP/s')
    print(f'Optimistic matrix-only time: {ops/ceiling:.3f} s')
    print(f'Target time: {seconds/6:.3f} s, required {ops/(seconds/6)/1e12:.3f} TFLOP/s')

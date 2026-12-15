"""CPU only. Run three isolated encoders against the same synthetic PNGs."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

from analyze import analyze


def run(exe, threads, images, writer, args):
    cmd = [str(exe.resolve()), '--model', str(args.model.resolve()), '--mmproj',
           str(args.mmproj.resolve()), '--threads', str(threads), '--max-tokens', '1024']
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', STRATA_VIT_PROF='1')
    with subprocess.Popen(cmd, cwd=images, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, env=env) as proc:
        try:
            if not proc.stdout.readline().startswith('READY'):
                raise RuntimeError('Encoder startup failed')
            for index in range(11):
                name = f's{index:02}'
                dst = images / (name + '.sve')
                start = time.monotonic()
                proc.stdin.write(f'ENC {name}.png {dst.name}\n')
                proc.stdin.flush()
                reply = proc.stdout.readline().split()
                elapsed = time.monotonic() - start
                if len(reply) < 4 or reply[0] != 'OK':
                    raise RuntimeError(f'Encoding failed for {name}')
                digest = hashlib.sha256(dst.read_bytes()).hexdigest()
                dst.unlink()
                role = 'stock' if exe == args.stock else 'optimized'
                writer.writerow(['batch', role, threads, name, *reply[1:4],
                                 round(elapsed, 3), digest])
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for flag in ['stock', 'optimized', 'model', 'mmproj', 'output']:
        p.add_argument('--' + flag, type=Path, required=True)
    args = p.parse_args()
    if args.stock.samefile(args.optimized):
        p.error('Choose two different executables')
    with tempfile.TemporaryDirectory() as folder, args.output.open('x') as f:
        subprocess.run([sys.executable, str(Path(__file__).resolve().with_name('synthetic.py'))],
                       cwd=folder, check=True)
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow('suite binary threads case tokens nx ny seconds sha256'.split())
        for exe, threads in [(args.optimized, 8), (args.optimized, 12), (args.stock, 8)]:
            run(exe, threads, Path(folder), writer, args)
    print(analyze(args.output))


if __name__ == '__main__':
    main()

"""Generate synthetic Qwen4 probes. Network access requires --run."""
import argparse
import json
import os
import random
import re
import sys
import time
import urllib.request
from pathlib import Path

PRESETS = {
    '15k': (406, 313, 'BX-73K2 RM-48V6 ZT-95L3'),
    '33k': (900, 20261209, 'BX-73K2 RM-48V6 ZT-95L3'),
    '83k': (2250, 20261211, 'BX-73K2 RM-48V6 ZT-95L3'),
    '242k': (6570, 20261223, 'BX-73K2 RM-48V6 ZT-95L3'),
    '498k': (13400, 20261215, 'JK-38X6 AN-27Q5 BG-81L4'),
    '1m': (27100, 20261216, 'CK-49D7 AV-16K3 UX-72J8'),
}


def needle(size, tag=''):
    count, seed, codes = PRESETS[size]
    rng = random.Random(seed)
    expected = dict(zip(('青岚', '赤汐', '松原'), codes.split()))
    markers = dict(zip((int(count*f) for f in (0.11, 0.51, 0.88)), expected.items()))
    lines = ['以下是混有大量背景记录的独立验收档案。']
    for i in range(count):
        if i in markers:
            name, code = markers[i]
            lines.append(f'验收记录 {i:04d}。项目={name}。最终回执={code}。状态=正式。')
        else:
            lines.append(f'audit {i:04d} node {rng.randrange(1000, 9999)} '
                         f'block {rng.getrandbits(28):07x} replica {rng.randrange(10, 99)} '
                         f'check {rng.getrandbits(24):06x} backup={rng.randrange(100, 999)}')
    lines.append('请从档案提取青岚、赤汐、松原的三个最终回执。只返回 JSON 对象，键为 "青岚"、"赤汐"、"松原"。')
    if tag or size == '15k':
        lines.insert(0, tag or 'A')
    return dict(name=size, prompt='\n'.join(lines), expected=expected,
                limit=256 if size in ('498k', '1m') else 180)


def request_body(case, model):
    return dict(model=model, temperature=0, seed=27, max_tokens=case['limit'],
                messages=[dict(role='system', content='严格遵守用户指定的返回格式。必须调用工具时，发出工具调用。'),
                          dict(role='user', content=case['prompt'])],
                chat_template_kwargs={'reasoning_effort': case.get('reasoning', 'off')})


def correct(content, expected):
    match = re.search(r'`{3}(?:json)?\s*(.*?)`{3}', content, re.S | re.I)
    try:
        obj = json.loads(match[1] if match else content)
    except ValueError:
        return False
    return json.dumps(obj, sort_keys=True) == json.dumps(expected, sort_keys=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('case', help=', '.join(PRESETS) + ' or a graded JSON case from synthetic.json')
    parser.add_argument('--tag', default='', help='fresh prefix for a retrieval test')
    parser.add_argument('--model', default='qwen4-35b-a3b')
    parser.add_argument('--run', action='store_true')
    parser.add_argument('--base-url', help='OpenAI-compatible API base ending in /v1')
    args = parser.parse_args()
    if args.case in PRESETS:
        case = needle(args.case, args.tag)
    else:
        cases = json.loads((Path(__file__).resolve().parents[1] / 'data/synthetic.json').read_text())
        case = next((c for c in cases if c['name'] == args.case and 'expected' in c), None)
        if not case:
            parser.error('unknown or ungraded case')
    raw = json.dumps(request_body(case, args.model), ensure_ascii=False).encode()
    if not args.run:
        print(json.dumps({'case': case['name'], 'bytes': len(raw), 'network': False}))
        return 0
    if not args.base_url:
        parser.error('--run requires --base-url')
    headers = {'Content-Type': 'application/json'}
    if os.getenv('QWEN_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['QWEN_API_KEY']
    req = urllib.request.Request(args.base_url.rstrip('/') + '/chat/completions', data=raw, headers=headers)
    class NoRedirect(urllib.request.HTTPRedirectHandler):
        def redirect_request(self, *args):
            return None
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    start = time.monotonic()
    with opener.open(req, timeout=1800) as response:
        result = json.load(response)
    passed = correct(result['choices'][0]['message']['content'] or '', case['expected'])
    usage = result.get('usage') or {}
    print(json.dumps(dict(case=args.case, passed=passed, wall_s=round(time.monotonic()-start, 3),
                          prompt_tokens=usage.get('prompt_tokens'),
                          cached_tokens=(usage.get('prompt_tokens_details') or {}).get('cached_tokens'))))
    return 0 if passed else 1


if __name__ == '__main__':
    sys.exit(main())

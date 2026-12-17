#!/usr/bin/env python3
"""Two-turn Qwen4 register probe for an idle, local PolyStrata text server.

Use the stock no-thinking template, --history-reuse and a fresh --log.
The second request appends the actual confirmation and the standalone
question. Labels from the answer key are never inserted in the question.
"""
import argparse
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import urllib.request

from benchmark_evidence import record_http_turn, verify_layerwise_question, verify_question_query

ROOT = Path(__file__).resolve().parents[2]
NAMES = ('Silver Marlin', 'Copper Petal', 'Aurora Lantern', 'Ivory Quill',
         'Emerald Finch', 'Opal Compass', 'Velvet Comet', 'Amber Falcon')
DEPTHS = (.052, .172, .315, .441, .552, .687, .803, .932)
HEADER = '<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\n'
TRAILER = '<|im_end|>\n<|im_start|>assistant\n<think></think>'


def register(encode, decode, length, seed, distractors):
    rng = random.Random(seed)
    first = 'Read the following museum shipping register for a later question. Acknowledge receipt by replying only OK.\n\n'
    last = '\nEnd of register. Reply only OK.'
    start = len(encode(HEADER + first))
    suffix = len(encode(last + TRAILER))
    available = length - start - suffix
    goods = ['books', 'tiles', 'textiles', 'stoneware', 'tin boxes', 'photo albums', 'small prints',
             'tapestries', 'porcelain bowls']
    remarks = ['The frame corners were protected with cardboard.',
               'All customs forms were attached to the courier copy.',
               'The storage clerk recorded minor wear on the outside of a wooden box.',
               'The registrar photographed the outer cartons.',
               'The conservation team recommended indoor storage.',
               'The dispatch record was filed for monthly review.']
    notes = ''.join(
        f'The staff at bay {rng.choice("BCDEGH")} inspected a shipment of {rng.choice(goods)}. '
        f'The driver signed the manifest at {rng.randrange(8, 18)}:{rng.randrange(60):02}. '
        f'{rng.choice(remarks)}\n' for _ in range(80))
    codes = rng.sample(range(100000, 999999), len(NAMES))
    used = set(codes)
    alternatives = [(a.split()[0], b.split()[1]) for a in NAMES for b in NAMES if a != b]

    def line(name, code):
        return f'The exhibit named {name} was shipped under crate label {code}. The registrar confirmed the seal.\n'

    def decoy():
        number = rng.randrange(100000, 999999)
        while number in used:
            number = rng.randrange(100000, 999999)
        used.add(number)
        a, b = rng.choice(alternatives)
        return line(f'{a} {b}', number)

    def filler(count):
        if distractors:
            text = ''.join(decoy() for _ in range(count // 16 + 5))
        else:
            size = count * 8 + 800
            text = (notes * (1 + size // len(notes)))[:size]
        return decode(encode(text)[:max(0, count - 2)]).rstrip('\n') + '.\n'

    position, document, targets = start, first, []
    for name, code, depth in zip(NAMES, codes, DEPTHS):
        part = filler(int(available * depth) + start - position) + line(name, code)
        document += part
        position += len(encode(part))
        targets.append(dict(name=name, code=str(code), depth=depth))
    document += filler(length - position - suffix - 6)
    # Account for newline and BPE merges without editing any target record.
    gap = length - len(encode(HEADER + document + last + TRAILER))
    if gap < 0:
        document = decode(encode(document)[:gap - 10]).rstrip() + '.\n'
        gap = length - len(encode(HEADER + document + last + TRAILER))
    if gap:
        gap = 1 + length - len(encode(HEADER + document + ' notes' + last + TRAILER))
    document += ' notes' * gap + last
    rng.shuffle(targets)
    question = ('What are the crate labels for the following exhibits in the museum shipping register? '
                'Return only the six-digit labels, one per line, in this order.\n'
                + '\n'.join(t['name'] for t in targets))
    if len(encode(HEADER + document + TRAILER)) != length:
        raise ValueError('Unexpected Qwen4 tokenizer or prompt size')
    if any(document.count(t['code']) != 1 or t['code'] in question for t in targets):
        raise ValueError('Ambiguous test labels')
    return document, question, targets


def score_register(answer, targets):
    """Keep missing-answer placeholders in their original one-line slots."""
    expected = [t['code'] for t in targets]
    lines = [line.strip() for line in answer.strip().splitlines()]
    labels = set(re.findall(r'(?<![0-9])[0-9]{6}(?![0-9])', answer))
    return dict(ordered=sum(a == b for a, b in zip(lines, expected)),
                present=sum(label in labels for label in expected),
                total=len(expected), exact=lines == expected)


def run(args):
    sys.path.insert(0, str(args.source / 'terminal/tools'))
    from strata_tokenizer import Tokenizer
    tokenizer = Tokenizer.from_gguf(args.model)
    def encode(text):
        return tokenizer.encode(text, parse_special=True)

    document, question, targets = register(encode, tokenizer.decode, args.length, args.seed, args.distractors)
    url = f'http://127.0.0.1:{args.port}/v1/chat/completions'
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    evidence = dict(status='running', strategy=args.strategy, length=args.length, seed=args.seed,
                    distractors=args.distractors, turns=[], targets=targets,
                    document_sha256=hashlib.sha256(document.encode()).hexdigest())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x', encoding='utf8') as file:
        json.dump(evidence, file)

    def save():
        tmp = args.output.with_suffix(args.output.suffix + '.tmp')
        tmp.write_text(json.dumps(evidence, ensure_ascii=False, indent=2) + '\n', encoding='utf8')
        tmp.replace(args.output)

    messages = []
    def turn(stage, text, limit):
        messages.append(dict(role='user', content=text))
        body = dict(model=args.alias, messages=messages, stream=False, temperature=0, seed=17, max_tokens=limit)
        return record_http_turn(opener, url, body, stage, args.worker_log, evidence, save, timeout=1200)

    try:
        doc = turn('document', document, 12)['response']
        ack = doc['choices'][0]['message']['content']
        if doc['usage']['prompt_tokens_details']['cached_tokens'] != 0:
            raise ValueError('The document was already cached, restart with an empty conversation cache')
        if ack.strip() != 'OK' or doc['usage']['prompt_tokens'] != args.length or doc['choices'][0]['finish_reason'] != 'stop':
            raise ValueError('Unexpected confirmation or document length, check the model and no-thinking template')
        messages.append(dict(role='assistant', content=ack))
        result = turn('question', question, 128)
        usage = result['response']['usage']
        cached = usage['prompt_tokens_details']['cached_tokens']
        end = usage['prompt_tokens']
        first = args.length + len(encode(ack + '<|im_end|>\n<|im_start|>user\n'))
        expected = [first, first + len(encode(question))]
        if not cached or end != expected[1] + len(encode(TRAILER)):
            raise ValueError('Question missed the conversation cache or the template differs')
        if args.strategy == 'layerwise':
            proof = verify_layerwise_question(result['native'], end, cached, args.block, range(3, 40, 4),
                                              expected, args.layerwise_query_scorer)
            proof['query_scorer'] = args.layerwise_query_scorer
        else:
            proof = verify_question_query(result['native'], end, cached, 512, 2048)
            if proof['query_span'][:2] != expected:
                raise ValueError('Legacy did not consume the intended question')
        answer = result['response']['choices'][0]['message']['content']
        evidence.update(status='pass', evidence=proof, cached_tokens=cached,
                        quality=score_register(answer, targets))
        print(json.dumps({k: evidence[k] for k in ('document_sha256', 'cached_tokens', 'evidence', 'quality')}))
    except Exception as error:
        evidence.update(status='fail', error=repr(error))
        raise
    finally:
        save()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=ROOT / 'backends/polystrata')
    parser.add_argument('--model', type=Path, required=True, help='local first GGUF shard for token counting')
    parser.add_argument('--alias', default='kvmem-polystrata-qwen4')
    parser.add_argument('--port', type=int, required=True)
    parser.add_argument('--strategy', choices=('layerwise', 'legacy'), default='layerwise')
    parser.add_argument('--layerwise-query-scorer', choices=('mean_k', 'qsa_indexer'), default='mean_k')
    parser.add_argument('--block', type=int, choices=(32, 64), default=32)
    parser.add_argument('--worker-log', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--length', type=int, default=32768, help='first prompt tokens, must exceed the resident window')
    parser.add_argument('--seed', type=int, default=1391)
    parser.add_argument('--distractors', action='store_true')
    options = parser.parse_args()
    if not 4096 <= options.length <= 262144:
        parser.error('--length must be in 4096..262144')
    if not options.worker_log.is_file():
        parser.error('Start a local worker with --log and supply its native log')
    run(options)

"""Model-free evidence guards for PolyStrata performance probes."""
import copy
import json
from pathlib import Path
import re
import time
import urllib.error
import urllib.request

ERROR_BODY_LIMIT = 64 * 1024


def record_http_turn(opener, url, body, stage, native_path, row, save, timeout=240):
    """Save intent before sending, and preserve evidence on transport failure.

    ``save`` publishes the caller's whole result object, preferably atomically.
    The HTTP exception still propagates after its bounded response body is saved.
    """
    native_path = Path(native_path)
    offset = native_path.stat().st_size if native_path.exists() else 0
    turn = {'stage': stage, 'request': copy.deepcopy(body), 'status': 'running',
            'native_log_offset': offset}
    row['turns'].append(turn)
    save()
    start = time.monotonic()
    try:
        request = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'),
                                         headers={'Content-Type': 'application/json'})
        with opener.open(request, timeout=timeout) as response:
            turn['http_status'] = getattr(response, 'status', 200)
            turn['response'] = json.load(response)
        turn['status'] = 'received'
    except urllib.error.HTTPError as error:
        turn.update(status='fail', http_status=error.code, error=repr(error))
        try:
            data = error.read(ERROR_BODY_LIMIT + 1)
            turn['error_body'] = data[:ERROR_BODY_LIMIT].decode('utf-8', errors='replace')
            turn['error_body_truncated'] = len(data) > ERROR_BODY_LIMIT
        except Exception as read_error:
            turn['error_body_read_error'] = repr(read_error)
        finally:
            error.close()
        raise
    except Exception as error:
        turn.update(status='fail', error=repr(error))
        raise
    finally:
        turn['wall_s'] = time.monotonic() - start
        try:
            data = native_path.read_bytes() if native_path.exists() else b''
            if len(data) < offset:
                raise ValueError('Native log was truncated during request')
            turn['native'] = data[offset:].decode('utf-8', errors='replace')
        except Exception as log_error:
            turn['native_log_error'] = repr(log_error)
        save()
    return turn


def verify_question_query(text, prompt_tokens, cached_tokens, query_limit, replay_limit):
    spans = [tuple(map(int, match)) for match in re.findall(
        r'^KVMEM_QUERY query_begin=(\d+) query_end=(\d+) prefix=(\d+)', text, re.M)]
    replays = [tuple(map(int, match)) for match in re.findall(
        r'^KVMEM_QUERY replay=1 reason=\S+ begin=(\d+) end=(\d+)', text, re.M)]
    if len(spans) != 1 or len(replays) != 1:
        raise ValueError('Question turn must contain its own Query span and replay')
    begin, end, prefix = spans[0]
    replay_begin, replay_end = replays[0]
    if not (cached_tokens <= begin == prefix and 0 < end - begin <= query_limit and end <= prompt_tokens):
        raise ValueError('Question Query span is outside its accepted prefix/token bounds')
    if not (replay_begin == begin and end <= replay_end <= prompt_tokens and 0 < replay_end - replay_begin <= replay_limit):
        raise ValueError('Question replay does not match its Query span/budget')
    return {'query_span': list(spans[0]), 'replay_span': list(replays[0]), 'scope': 'question_turn_only'}


def verify_layerwise_question(text, prompt_tokens, cached_tokens, block_tokens, model_layers, expected_span,
                              query_scorer='mean_k'):
    """Check one question turn against independent tokenizer and model geometry."""
    records = []
    for line in text.splitlines():
        if line.startswith('KVMEM_'):
            tag, *fields = line.split()
            records.append((tag[6:], dict(field.split('=', 1) for field in fields if '=' in field)))

    def rows(tag):
        return [row for event, row in records if event == tag]

    def one(tag):
        found = rows(tag)
        if len(found) != 1:
            raise ValueError(f'Expected one question-turn KVMEM_{tag}')
        return found[0]

    def match(row, **required):
        for field, value in required.items():
            if row.get(field) != str(value):
                raise ValueError(f'Unexpected Layerwise {field}, expected {value}')

    begin, end = expected_span
    layers = list(model_layers)
    if (block_tokens not in (32, 64) or not layers or layers != sorted(set(layers))
            or not 0 < cached_tokens <= begin < end <= prompt_tokens):
        raise ValueError('Invalid Layerwise question geometry')
    aligned = begin // block_tokens * block_tokens
    if cached_tokens > aligned or any(r.get('phase') in ('probe', 'replay') for r in rows('PROFILE')) \
            or any(r.get('replay') == '1' for r in rows('QUERY')):
        raise ValueError('Question crossed its aligned boundary or used probe/replay')
    match(one('LAYER_REUSE'), bound=aligned, resume=cached_tokens)
    match(one('LAYER_REQUEST'), mode='current_q', reuse=cached_tokens, query_begin=begin,
          query_end=end, evaluation_begin=aligned, prompt_end=prompt_tokens, probe=0, replay=0)
    match(one('REUSE'), actual_tokens=cached_tokens, query_begin=begin, query_end=end,
          requested_query_begin=begin, requested_query_end=end)
    projected = prompt_tokens - aligned
    if query_scorer not in ('mean_k', 'qsa_indexer'):
        raise ValueError('Unknown Layerwise Query scorer')
    source = 'qsa_indexer' if query_scorer == 'qsa_indexer' else 'pre_rope_gpu'
    scored = min(1024, end - begin) if query_scorer == 'qsa_indexer' else end - begin
    match(one('LAYER_ACCEPT'), layers=len(layers), frontier=prompt_tokens, probe=0, replay=0,
          projected=projected * len(layers), attended=projected * len(layers), scored=scored * len(layers))
    queries = rows('LAYER_Q')
    moves = [r for r in rows('LAYER_TRANSFER') if r.get('event') == 'query']
    # Each projection logs its timing immediately after its transfer fence.
    sequence = [tag for tag, row in records if tag in ('LAYER_REQUEST', 'LAYER_Q', 'LAYER_ACCEPT')
                or (tag == 'LAYER_TRANSFER' and row.get('event') == 'query')]
    if sequence != ['LAYER_REQUEST'] + ['LAYER_TRANSFER', 'LAYER_Q'] * len(layers) + ['LAYER_ACCEPT']:
        raise ValueError('Incomplete or out-of-order Layerwise projection or restore evidence')
    for index, layer in enumerate(layers):
        match(queries[index], layer=layer, ordinal=index, projection_begin=aligned,
              rows=projected, user_rows=end - begin, source=source, picks=1)
        history = int(queries[index].get('history', '0'))
        if not 0 < history <= aligned or history % block_tokens or not moves[index].get('digest'):
            raise ValueError('Invalid Layerwise resident view')
        match(moves[index], layer=layer, visible=history, pages=history // block_tokens)
    if len({r['visible'] for r in moves}) != 1 or any(r.get('cold') != '0' for r in rows('LAYER_PRESSURE')):
        raise ValueError('Inconsistent Layerwise geometry or cold Pressure')
    return {'query_span': [begin, end], 'evaluation_span': [aligned, prompt_tokens],
            'distinct_maps': len({r['digest'] for r in moves}), 'layers': layers, 'scope': 'question_turn_only'}


def validate_performance_input(raw):
    if raw.get('smoke_only') or raw.get('measurement_kind') == 'smoke':
        raise ValueError('Smoke-only runs are runner validation, not performance samples')
    if raw.get('status') != 'pass':
        raise ValueError('Only completed, passing runs can be summarized')


def input_provenance(raw):
    provenance = {key: raw[key] for key in
                  ('started', 'workers', 'rounds', 'measurement_kind', 'reconstructed_harness') if key in raw}
    provenance['smoke_only'] = raw.get('smoke_only')
    return provenance

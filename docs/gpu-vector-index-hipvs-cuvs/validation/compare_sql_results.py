#!/usr/bin/env python3
"""Compare development SQL reports; GPU/resource/CPU/recovery gates remain external."""
import argparse
import json
import math
from pathlib import Path


def compare_reports(baseline, candidate, dataset):
    issues = []
    for key in ('protocol_version', 'base_sha256', 'query_sha256', 'id_mapping', 'rows', 'dim', 'nq'):
        if key not in baseline or key not in candidate or baseline[key] != candidate[key]:
            issues.append('input_mismatch:' + key)
    for key in ('base_sha256', 'query_sha256'):
        if any(not isinstance(r.get(key), str) or len(r[key]) != 64 for r in (baseline, candidate)):
            issues.append('missing_input_identity:' + key)
    if any(r.get('library') != 'cuvs' for r in (baseline, candidate)):
        issues.append('comparison_requires_frozen_gpu_baseline')
    expected_dim = 128 if dataset == 'sift' else 256
    if any(r.get('rows') != 250000 or r.get('dim') != expected_dim or r.get('nq') != 4096 for r in (baseline, candidate)):
        issues.append('non_formal_shape_or_query_count')
    def positive(value):
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError('Expected a finite positive timing or QPS')
        return value
    build_speedup = positive(baseline['build_including_first_query_seconds']) / positive(candidate['build_including_first_query_seconds'])
    ratios = []
    for k in (10, 100):
        b, c = baseline[f'top{k}'], candidate[f'top{k}']
        ratios.append(positive(c['qps']) / positive(b['qps']))
        for block in (b, c):
            if isinstance(block['recall'], bool) or not isinstance(block['recall'], (int, float)) or not math.isfinite(block['recall']) or not 0 <= block['recall'] <= 1:
                raise ValueError('Recall must be finite and in [0,1]')
        minimum = .95 if dataset == 'sift' else (.90 if k == 10 else .85)
        if c['recall'] < minimum - 1e-12:
            issues.append(f'recall@{k}_minimum')
        if b['recall'] - c['recall'] > .005 + 1e-12:
            issues.append(f'recall@{k}_baseline_delta')
        if c.get('result_integrity') is not True or b.get('result_integrity') is not True:
            issues.append(f'result_integrity@{k}')
    query_speedup = math.sqrt(ratios[0] * ratios[1])
    if query_speedup < .90 - 1e-12:
        issues.append('query_regression')
    return {'scope': 'development comparison only; not an official score',
            'build_speedup': build_speedup, 'query_speedup': query_speedup,
            'quality_and_throughput_checks_pass': not issues, 'issues': issues,
            'unchecked': ['GPU path/profiler', 'relative and physical VRAM', 'host memory',
                          'CPU VSAG functionality', 'recovery/stability', 'official hidden data']}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--candidate', type=Path, required=True)
    p.add_argument('--dataset', choices=['sift', 'second'], required=True)
    p.add_argument('--output', type=Path)
    args = p.parse_args()
    result = compare_reports(json.loads(args.baseline.read_text()), json.loads(args.candidate.read_text()), args.dataset)
    encoded = json.dumps(result, indent=2)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(encoded + '\n')
    print(encoded)
    return 0 if result['quality_and_throughput_checks_pass'] else 1


if __name__ == '__main__':
    raise SystemExit(main())

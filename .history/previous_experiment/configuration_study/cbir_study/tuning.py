from __future__ import annotations

from copy import deepcopy
from itertools import product
from pathlib import Path
import time

from . import __version__
from .bank import all_variants, fuse, variant_key
from .common import StudyError, canonical, fingerprint, source_fingerprint, write_csv, write_json
from .config import FEATURES, dimension, validate_weights, weight_grid
from .metrics import Evaluator


def evaluator_for(state, queries, grades, eligible):
    return Evaluator(grades, eligible, [q['query_id'] for q in queries],
                     [q['source_type'] for q in queries], [g['candidate_id'] for g in state['gallery']])


def quality(metrics, profile):
    active = [k for k in FEATURES if profile['weights'][k] > 0]
    # Metrics first; use smaller effective vectors only to resolve exact metric ties.
    return tuple(metrics[k] for k in ('ndcg@5', 'p@5', 'p@10', 'p@20')) + (
        -sum(dimension(k, profile['features'][k]) for k in active), -len(active))


def export_details(directory, suffix, evaluator, scores, metadata):
    summary, per_query, top = evaluator.evaluate(scores, details=True)
    write_json(Path(directory) / f'metrics_{suffix}.json', {**metadata, 'metrics': summary})
    write_csv(Path(directory) / f'per_query_{suffix}.csv', per_query)
    write_csv(Path(directory) / f'top20_{suffix}.csv', top)
    return summary


def tune(bank, state, queries, grades, eligible, label_key, baseline, search,
         output_dir, mode='joint', log=print, reference_info=None):
    if mode not in ('joint', 'coordinate'):
        raise StudyError('search-mode cần là joint hoặc coordinate.')
    evaluator = evaluator_for(state, queries, grades, eligible)
    if not (evaluator.idcg > 0).any():
        raise StudyError('Mọi truy vấn dev đều có IDCG=0; không thể chọn cấu hình có ý nghĩa.')
    started = time.perf_counter()
    variants = all_variants(baseline, search)
    bank.ensure(variants)
    components = {k: {variant_key(k, p): bank.scores(k, p, queries) for p in variants[k]} for k in FEATURES}
    extraction_seconds = time.perf_counter() - started
    trials, seen, combination_cache = [], {}, {}
    best = None

    def score_profile(profile, stage):
        nonlocal best
        profile = deepcopy(profile)
        profile['weights'] = validate_weights(profile['weights'])
        key = fingerprint({'features': profile['features'], 'weights': profile['weights']})
        if key in seen:
            return seen[key]
        scores = fuse({k: components[k][variant_key(k, profile['features'][k])] for k in FEATURES}, profile['weights'])
        metrics = evaluator.evaluate(scores)
        item = {'profile': profile, 'metrics': metrics, 'trial_id': key[:20]}
        seen[key] = item
        trials.append({'trial_id': item['trial_id'], 'stage': stage,
                       'features_json': canonical(profile['features']),
                       **{f'w_{k}': profile['weights'][k] for k in FEATURES}, **metrics})
        if best is None or quality(metrics, profile) > quality(best['metrics'], best['profile']):
            best = item
        return item

    legacy = score_profile(baseline, 'baseline_legacy')
    equal_profile = deepcopy(baseline)
    equal_profile['weights'] = {k: .25 for k in FEATURES}
    equal = score_profile(equal_profile, 'baseline_equal')
    # Standalone trials explain the effect of each descriptor; they use dev labels only.
    shortlisted = {}
    for kind in FEATURES:
        single = []
        for params in variants[kind]:
            profile = deepcopy(baseline)
            profile['features'][kind] = params
            profile['weights'] = {k: float(k == kind) for k in FEATURES}
            single.append((score_profile(profile, f'single_{kind}'), params))
        single.sort(key=lambda pair: quality(pair[0]['metrics'], pair[0]['profile']), reverse=True)
        shortlisted[kind] = [p for _, p in single[:search['shortlist_per_feature']]]

    grid = list(weight_grid(search['weight_step']))

    def search_weights(features, stage):
        key = fingerprint(features)
        if key in combination_cache:
            return combination_cache[key]
        winner = None
        for weights in grid:
            profile = deepcopy(baseline)
            profile['features'], profile['weights'] = deepcopy(features), weights
            item = score_profile(profile, stage)
            if winner is None or quality(item['metrics'], item['profile']) > quality(winner['metrics'], winner['profile']):
                winner = item
        combination_cache[key] = winner
        return winner

    if mode == 'joint':
        choices = [search['features'][k] for k in FEATURES]
        count = 1
        for values in choices:
            count *= len(values)
        log(f'Thử đầy đủ {count} tổ hợp đặc trưng × {len(grid)} bộ trọng số trên dev.')
        for i, values in enumerate(product(*choices), 1):
            search_weights(dict(zip(FEATURES, values)), 'joint')
            log(f'Tổ hợp {i}/{count}: nDCG@5 tốt nhất hiện tại = {best["metrics"]["ndcg@5"]:.6f}')
    else:
        current = {k: shortlisted[k][0] for k in FEATURES}
        search_weights(current, 'coordinate_initial')
        for round_number in range(1, search['coordinate_rounds'] + 1):
            previous = fingerprint(current)
            for kind in FEATURES:
                winner = search_weights(current, f'coordinate_{round_number}')
                for params in shortlisted[kind]:
                    proposal = deepcopy(current)
                    proposal[kind] = params
                    item = search_weights(proposal, f'coordinate_{round_number}')
                    if quality(item['metrics'], item['profile']) > quality(winner['metrics'], winner['profile']):
                        winner = item
                current = deepcopy(winner['profile']['features'])
            log(f'Vòng tinh chỉnh {round_number}: nDCG@5 = {best["metrics"]["ndcg@5"]:.6f}')
            if fingerprint(current) == previous:
                break

    result = deepcopy(best['profile'])
    result['selection'] = {
        'program_version': __version__, 'program_fingerprint': source_fingerprint(), 'split': 'dev', 'mode': mode,
        'dataset_fingerprint': state['dataset_fingerprint'], 'split_fingerprint': state['split_fingerprint'],
        'dev_labels_fingerprint': label_key, 'search_space_fingerprint': fingerprint(search),
        'implementation_fingerprint': bank.impl_key,
        'weight_step': search['weight_step'], 'unique_trials': len(trials),
        'feature_combinations_searched': len(combination_cache), 'dev_metrics': best['metrics'],
        'scope': 'Best among declared finite grid plus legacy/equal/standalone baselines; no claim beyond tested candidates.'
                 if mode == 'joint' else 'Best found by shortlist and coordinate search; interactions may be missed.',
        'tie_break': 'ndcg@5, p@5, p@10, p@20, fewer active dimensions, fewer active descriptors, first trial',
        'reference_provenance': reference_info or {'interpretation': 'Not supplied'},
    }
    output_dir = Path(output_dir)
    write_json(output_dir / 'best_config.json', result)
    write_csv(output_dir / 'trials.csv', trials)
    write_csv(output_dir / 'baseline_comparison_dev.csv', [
        {'name': name, **item['metrics']} for name, item in (('legacy', legacy), ('equal', equal), ('selected', best))])
    final_scores = fuse({k: components[k][variant_key(k, result['features'][k])] for k in FEATURES}, result['weights'])
    summary = export_details(output_dir, 'dev', evaluator, final_scores,
                             {'split': 'dev', 'profile_fingerprint': fingerprint(result), 'labels_fingerprint': label_key,
                              'reference_provenance': result['selection']['reference_provenance']})
    write_json(output_dir / 'run_dev.json', {
        'feature_and_similarity_seconds': extraction_seconds, 'total_seconds': time.perf_counter() - started,
        'selection': result['selection'], 'read_test_grades': False, 'cache': bank.statistics,
        'warning': 'Dev metrics are selection metrics, not an independent estimate of final quality.'})
    return result, summary

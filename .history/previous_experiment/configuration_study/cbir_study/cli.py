from __future__ import annotations

import argparse
from pathlib import Path
import sys
import time

from .bank import FeatureBank, all_variants, fuse
from .common import StudyError, fingerprint, source_fingerprint, write_json
from .config import FEATURES, PROJECT_ROOT, STUDY_ROOT, load_profile, load_search
from .data import load_grades, load_state, prepare, readiness, reference_provenance
from .parity import check_legacy
from .tuning import evaluator_for, export_details, tune


def parser():
    root = argparse.ArgumentParser(description='Thực nghiệm CBIR độc lập: cấu hình đặc trưng, trọng số và đánh giá có tham chiếu.')
    commands = root.add_subparsers(dest='command', required=True)
    help_text = {
        'prepare': 'Khử trùng kho ảnh, cố định dev/test và tạo CSV chấm điểm trống.',
        'status': 'Thống kê truy vấn, ứng viên và số cặp cần chấm.',
        'validate-labels': 'Kiểm tra tính đầy đủ/hợp lệ của điểm tham chiếu.',
        'parity': 'So sánh cấu hình gốc với hàm trích xuất và so khớp của demo.',
        'precompute': 'Trích xuất và lưu cache đặc trưng; không cần điểm tham chiếu.',
        'tune': 'Chọn cấu hình bằng dev; không dùng điểm test.',
        'evaluate': 'Đánh giá một cấu hình đã cố định, mặc định trên test.'}
    for name, help_value in help_text.items():
        sub = commands.add_parser(name, help=help_value)
        sub.add_argument('--project-root', type=Path, default=PROJECT_ROOT)
        sub.add_argument('--study-dir', type=Path, help='Thư mục dữ liệu/cache/kết quả; mặc định project-root/configuration_study.')
        if name in ('parity', 'precompute', 'tune'):
            sub.add_argument('--baseline', type=Path, default=STUDY_ROOT / 'configs/baseline.json')
        if name in ('precompute', 'tune'):
            sub.add_argument('--search-space', type=Path, default=STUDY_ROOT / 'configs/search_space.json')
        if name in ('validate-labels', 'tune', 'evaluate'):
            sub.add_argument('--labels', type=Path, help='Mặc định study-dir/data/relevance.csv.')
        if name == 'prepare':
            sub.add_argument('--gallery', type=Path)
            sub.add_argument('--queries', type=Path)
            sub.add_argument('--seed', type=int, default=20261129)
            sub.add_argument('--dev-fraction', type=float, default=.7)
        elif name == 'validate-labels':
            sub.add_argument('--split', choices=('all', 'dev', 'test'), default='all')
        elif name == 'parity':
            sub.add_argument('--samples', type=int, default=12)
        elif name == 'precompute':
            sub.add_argument('--baseline-only', action='store_true')
        elif name == 'tune':
            sub.add_argument('--search-mode', choices=('joint', 'coordinate'), default='joint')
            sub.add_argument('--output-dir', type=Path)
        elif name == 'evaluate':
            sub.add_argument('--profile', type=Path, help='Mặc định study-dir/results/best_config.json.')
            sub.add_argument('--split', choices=('dev', 'test'), default='test')
            sub.add_argument('--output-dir', type=Path)
    return root


def execute(args):
    project = args.project_root.resolve()
    study = (args.study_dir or project / 'configuration_study').resolve()
    if args.command == 'prepare':
        result = prepare(project, args.queries or project / 'query_dataset_100/queries.csv',
                         args.gallery or project / 'wine_images', study, args.seed, args.dev_fraction)
        write_json(study / 'data/readiness.json', result)
        return result
    state = load_state(project, study)
    if args.command == 'status':
        result = readiness(state)
        labels = study / 'data/relevance.csv'
        if labels.is_file():
            try:
                _, _, eligible, _ = load_grades(labels,state,'all')
                result['relevance_status'] = 'complete'
                result['completed_labels'] = int(eligible.sum())
                result['reference_provenance'] = reference_provenance(labels,state,'all')
            except StudyError as exc:
                result['relevance_status'] = 'incomplete_or_invalid'
                result['label_error'] = str(exc)
        return result
    if args.command == 'validate-labels':
        queries, _, eligible, label_key = load_grades(args.labels or study / 'data/relevance.csv', state, args.split)
        return {'valid': True, 'split': args.split, 'query_count': len(queries),
                'label_count': int(eligible.sum()), 'labels_fingerprint': label_key,
                'reference_provenance': reference_provenance(args.labels or study / 'data/relevance.csv',state,args.split)}
    if args.command == 'parity':
        result = check_legacy(project, state, load_profile(args.baseline), args.samples)
        write_json(study / 'results/parity.json', result)
        return {k: v for k, v in result.items() if k not in ('images', 'legacy_files_sha256')}
    if args.command == 'precompute':
        baseline = load_profile(args.baseline)
        search = None if args.baseline_only else load_search(args.search_space, baseline)
        bank = FeatureBank(project, state, baseline['preprocessing'], study / 'cache')
        started = time.perf_counter()
        bank.ensure(all_variants(baseline, search))
        result = {**bank.statistics, 'seconds': time.perf_counter() - started,
                  'implementation_fingerprint': bank.impl_key}
        write_json(study / 'results/precompute.json', result)
        return result
    if args.command == 'tune':
        # Fail early on missing reference data, before any costly feature processing.
        queries, grades, eligible, label_key = load_grades(args.labels or study / 'data/relevance.csv', state, 'dev')
        baseline = load_profile(args.baseline)
        search = load_search(args.search_space, baseline)
        bank = FeatureBank(project, state, baseline['preprocessing'], study / 'cache')
        result, metrics = tune(bank, state, queries, grades, eligible, label_key, baseline, search,
                               args.output_dir or study / 'results', args.search_mode,
                               reference_info=reference_provenance(args.labels or study / 'data/relevance.csv',state,'dev'))
        return {'selected_features': result['features'], 'selected_weights': result['weights'],
                'dev_metrics': metrics, 'scope': result['selection']['scope']}
    if args.command == 'evaluate':
        profile = load_profile(args.profile or study / 'results/best_config.json')
        selection = profile.get('selection', {})
        if selection.get('program_fingerprint', source_fingerprint()) != source_fingerprint():
            raise StudyError('Mã chương trình đã thay đổi từ lúc chọn cấu hình; cần giữ đúng phiên bản hoặc chạy thí nghiệm mới.')
        for key in ('dataset_fingerprint', 'split_fingerprint'):
            if key in selection and selection[key] != state[key]:
                raise StudyError(f'Cấu hình đã chọn thuộc dữ liệu/cách chia khác: {key}.')
        queries, grades, eligible, label_key = load_grades(args.labels or study / 'data/relevance.csv', state, args.split)
        bank = FeatureBank(project, state, profile['preprocessing'], study / 'cache')
        if selection.get('implementation_fingerprint', bank.impl_key) != bank.impl_key:
            raise StudyError('Mã trích xuất/thư viện đã thay đổi từ lúc chọn cấu hình; cần chạy thí nghiệm phiên bản mới.')
        started = time.perf_counter()
        bank.ensure({k: [profile['features'][k]] for k in FEATURES})
        scores = fuse({k: bank.scores(k, profile['features'][k], queries) for k in FEATURES}, profile['weights'])
        evaluator = evaluator_for(state, queries, grades, eligible)
        output = args.output_dir or study / f'results/evaluation_{args.split}_{fingerprint(profile)[:12]}'
        summary = export_details(output, args.split, evaluator, scores, {
            'split': args.split, 'profile_fingerprint': fingerprint(profile), 'labels_fingerprint': label_key,
            'dataset_fingerprint': state['dataset_fingerprint'], 'split_fingerprint': state['split_fingerprint'],
            'reference_provenance': reference_provenance(args.labels or study / 'data/relevance.csv',state,args.split),
            'processing_seconds': time.perf_counter() - started})
        write_json(output / 'evaluated_config.json', profile)
        return {'metrics': summary, 'output_dir': str(output)}
    raise StudyError('Lệnh không được hỗ trợ.')


def main(argv=None):
    args = parser().parse_args(argv)
    try:
        result = execute(args)
    except (StudyError, OSError) as exc:
        print(f'LỖI: {exc}', file=sys.stderr)
        return 2
    import json
    print(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False))
    return 0

from pathlib import Path
import argparse
import json
import os
import sys
import tempfile

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
CODE_DIR = PROJECT_DIR / 'code'
sys.path.insert(0, str(CODE_DIR))

from cbir_config import load_config, CONFIG_PATH, DATABASE_PATH
from database import WineDatabase
from tp_clustering import pairwise_tp_distances, fit_kmedoids, locate_elbow


K_VALUES = list(range(2, 101))


def run_study(vectors, cluster_counts, seed=0, max_iter=100, progress=print):
    distances = pairwise_tp_distances(vectors)
    records = []
    for k in cluster_counts:
        model = fit_kmedoids(distances, k, seed, max_iter)
        records.append(dict(k=k, cost=model.cost))

    first, last = records[0], records[-1]
    progress(f'{"K":>4} {"Chi phí ước tính":>20} {"Chi phí thực":>20} {"Chi phí giảm":>20}')
    progress('-' * 67)
    for row in records:
        x = (row['k'] - first['k']) / (last['k'] - first['k'])
        line_y = 1 - x
        estimated_cost = last['cost'] + line_y * (first['cost'] - last['cost'])
        row['estimated_cost'] = estimated_cost
        row['cost_reduction'] = estimated_cost - row['cost']
        progress(f"{row['k']:4d} {estimated_cost:20.6f} {row['cost']:20.6f} {row['cost_reduction']:20.6f}")
    return records


def write_config(path, config):
    path = Path(path)
    handle, temporary = tempfile.mkstemp(prefix='.config_', suffix='.json', dir=path.parent)
    try:
        with os.fdopen(handle, 'w', encoding='utf-8') as stream:
            json.dump(config, stream, ensure_ascii=False, indent=2)
            stream.write('\n')
        os.replace(temporary, path)
    finally:
        if Path(temporary).exists():
            Path(temporary).unlink()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', type=Path, default=CONFIG_PATH)
    parser.add_argument('--db', type=Path, default=DATABASE_PATH)
    parser.add_argument('--seed', type=int, default=None,
                        help='Mã khởi tạo cố định; mặc định đọc từ config.json.')
    parser.add_argument('--max-iter', type=int, default=100)
    parser.add_argument('--minimum-strength', type=float, default=0.05,
                        help='Độ lệch chuẩn hóa tối thiểu để báo có điểm Elbow.')
    parser.add_argument('--apply', action='store_true', help='Ghi K đề xuất sau đó cần chạy cap_nhat_du_lieu.bat.')
    args = parser.parse_args(argv)
    if (args.max_iter < 1 or (args.seed is not None and args.seed < 0)
            or not 0 < args.minimum_strength < 1):
        parser.error('Seed, max-iter hoặc minimum-strength không hợp lệ.')

    config = load_config(args.config)
    seed = config['clustering']['seed'] if args.seed is None else args.seed
    database = WineDatabase(args.db, config, read_only=True)
    _, vectors = database.load_tp_bank()
    counts = [k for k in K_VALUES if k <= len(vectors)]
    if len(counts) < 3:
        raise ValueError('Cần ít nhất ba giá trị K hợp lệ để tìm Elbow.')

    records = run_study(vectors, counts, seed, args.max_iter,
                        progress=lambda line: print(line, flush=True))
    chosen_k, _ = locate_elbow(counts, [row['cost'] for row in records], args.minimum_strength)
    if chosen_k is not None and args.apply:
        current_config = load_config(args.config)
        current_config['clustering'].update(enabled=True, n_clusters=chosen_k,
                                             seed=seed, max_iter=args.max_iter)
        write_config(args.config, current_config)
    return chosen_k


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    try:
        main()
    except (ValueError, OSError) as error:
        print(f'Lỗi: {error}', file=sys.stderr)
        raise SystemExit(1)

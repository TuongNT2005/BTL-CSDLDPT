"""Đánh giá cấu hình hiện tại bằng điểm tham chiếu, không dùng loại rượu làm đáp án.

Chạy: python evaluate_system.py
Đọc cùng queries.csv và grades.csv của chương trình thực nghiệm; đo đúng
luồng tìm kiếm hiện tại, bao gồm bước chọn cụm khi cấu hình bật phân cụm.
"""
from pathlib import Path
import argparse
import sys

import numpy as np

from cbir_config import PROJECT_DIR, DATABASE_PATH, IMAGES_DIR
from search_engine import WineSearchEngine

sys.path.insert(0, str(PROJECT_DIR / 'cbir_experiment'))
from load_data import load_gallery, load_queries, load_grades
from evaluate import prepare_reference


def ranking_metrics(ranked_grades, idcg, discount):
    """Ảnh chưa trả về không đóng góp điểm; IDCG vẫn lấy từ toàn kho hợp lệ."""
    ranked_grades = np.asarray(ranked_grades, dtype=np.int8)
    top = ranked_grades[:5]
    dcg = float(((2.0 ** top - 1) * discount[:len(top)]).sum())
    metrics = {'ndcg_at_5': dcg / idcg if idcg > 0 else 0.0}
    for k in (5, 10, 20):
        metrics[f'precision_at_{k}'] = float((ranked_grades[:k] >= 2).sum() / k)
    return metrics


def evaluate_system(db_path=None, input_dir=None, images_dir=None):
    input_dir = Path(input_dir or PROJECT_DIR / 'cbir_experiment/input')
    images_dir = Path(images_dir or IMAGES_DIR)
    engine = WineSearchEngine(db_path=db_path or DATABASE_PATH)
    gallery = load_gallery(images_dir)
    queries = load_queries(input_dir / 'queries.csv', gallery)
    grades, eligible = load_grades(input_dir / 'grades.csv', queries, gallery)
    reference = prepare_reference(grades, eligible)
    image_index = {image['filename']: row for row, image in enumerate(gallery)}
    if set(image_index) != {image['filename'] for image in engine.metadata}:
        raise ValueError('Kho ảnh đánh giá không khớp CSDL.')

    measurements = []
    for row, query in enumerate(queries):
        result = engine.search(query['path'], top_k=20,
                               exclude_filename=query['exclude_filename'] or None)
        ranked = [grades[row, image_index[image['filename']]] for image in result['results']]
        metrics = ranking_metrics(ranked, reference['idcg'][row], reference['discount'])
        measurements.append(dict(**metrics, candidates=result['candidate_count'],
                                 query_ms=result['total_time_ms']))
    averages = {name: float(np.mean([row[name] for row in measurements]))
                for name in measurements[0]}
    print(f"Cấu hình: {engine.config['name']}; {len(queries)} truy vấn; {len(gallery)} ảnh kho")
    print('Đánh giá theo bộ điểm tham chiếu hiện có, gồm điểm AI ước lượng.')
    print('Luồng tìm kiếm: ' + ('lọc cụm TP và xếp hạng' if engine.cluster_index is not None else 'quét toàn bộ'))
    print(f"{'nDCG@5':>10} {'P@5':>10} {'P@10':>10} {'P@20':>10} {'Ứng viên TB':>14} {'Truy vấn TB, ms':>18}")
    print(f"{averages['ndcg_at_5']:10.4f} {averages['precision_at_5']:10.4f} "
          f"{averages['precision_at_10']:10.4f} {averages['precision_at_20']:10.4f} "
          f"{averages['candidates']:14.1f} {averages['query_ms']:18.2f}")
    return averages


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--db', type=Path, default=DATABASE_PATH)
    parser.add_argument('--images', type=Path, default=IMAGES_DIR)
    parser.add_argument('--input', type=Path, default=PROJECT_DIR / 'cbir_experiment/input')
    args = parser.parse_args()
    return evaluate_system(args.db, args.input, args.images)


if __name__ == '__main__':
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    try:
        main()
    except (ValueError, OSError) as error:
        print(f'Lỗi: {error}', file=sys.stderr)
        raise SystemExit(1)

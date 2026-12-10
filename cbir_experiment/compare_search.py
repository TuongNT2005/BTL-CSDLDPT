"""So sánh quét toàn bộ với lọc cụm TP trên cùng 100 ảnh truy vấn.

Chạy từ thư mục gốc: python -X utf8 cbir_experiment/compare_search.py
Chương trình chỉ in bảng kết quả trên terminal, không mở giao diện.
"""
from copy import deepcopy
from pathlib import Path
import sys

import numpy as np

PROJECT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_DIR / "code"))

from cbir_config import load_config
from search_engine import WineSearchEngine
from evaluate_system import ranking_metrics
from load_data import load_gallery, load_queries, load_grades
from evaluate import prepare_reference


def evaluate_mode(config, queries, grades, reference, image_columns):
    """Chạy từng truy vấn rồi lấy trung bình các chỉ số của một cách tìm kiếm."""
    engine = WineSearchEngine(config=config)
    measurements = []
    for row, query in enumerate(queries):
        result = engine.search(
            query["path"], top_k=5,
            exclude_filename=query["exclude_filename"] or None,
        )
        ranked_grades = [
            grades[row, image_columns[image["filename"]]]
            for image in result["results"]
        ]
        metrics = ranking_metrics(
            ranked_grades, reference["idcg"][row], reference["discount"],
        )
        measurements.append({
            "ndcg": metrics["ndcg_at_5"],
            "precision": metrics["precision_at_5"],
            "candidates": result["candidate_count"],
            "ms": result["total_time_ms"],
        })
    return {
        name: float(np.mean([row[name] for row in measurements]))
        for name in measurements[0]
    }


def main():
    config = load_config()
    input_dir = PROJECT_DIR / "cbir_experiment/input"
    gallery = load_gallery(PROJECT_DIR / "wine_images")
    queries = load_queries(input_dir / "queries.csv", gallery)
    grades, eligible = load_grades(input_dir / "grades.csv", queries, gallery)
    reference = prepare_reference(grades, eligible)
    image_columns = {image["filename"]: i for i, image in enumerate(gallery)}

    print(f"Cấu hình {config['name']}; {len(gallery)} ảnh kho; "
          f"{len(queries)} truy vấn; K={config['clustering']['n_clusters']}", flush=True)
    print("Cùng bộ điểm tham chiếu hiện có, gồm điểm AI ước lượng.", flush=True)
    print(f"{'Cách tìm kiếm':<20}{'nDCG@5':>10}{'P@5':>10}"
          f"{'Ứng viên TB':>15}{'Thời gian TB, ms':>20}", flush=True)
    print("-" * 75, flush=True)
    for enabled, name in [(False, "Quét toàn bộ"), (True, "Lọc cụm TP")]:
        settings = deepcopy(config)
        settings["clustering"]["enabled"] = enabled
        scores = evaluate_mode(settings, queries, grades, reference, image_columns)
        print(f"{name:<20}{scores['ndcg']:10.4f}{scores['precision']:10.4f}"
              f"{scores['candidates']:15.2f}{scores['ms']:20.2f}", flush=True)


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    main()

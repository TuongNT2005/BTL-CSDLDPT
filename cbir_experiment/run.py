"""Đọc 3 đầu vào → chạy từng cấu hình có sẵn → xuất một bảng xếp hạng."""
from pathlib import Path
import argparse
import csv
import sys
import time

import numpy as np

from load_data import (FEATURES, CONFIG_COLUMNS, feature_parameters, load_configurations,
                       load_gallery, load_queries, load_grades)
from features import preprocess_image, extract_feature, compute_similarities
from evaluate import METRIC_COLUMNS, prepare_reference, evaluate_scores

BASE_DIR = Path(__file__).resolve().parent


def prepare_similarities(configs, queries, gallery, log=print):
    """Tính mỗi đặc trưng/tham số một lần rồi dùng lại cho các bộ trọng số.

    Ví dụ: 286 cấu hình chỉ khác trọng số đều dùng chung ma trận GCH [8,4,4].
    Bộ nhớ đệm nằm trong RAM; không phát sinh thêm tệp cache.
    """
    requested = set()
    for config in configs:
        for name, parameters in feature_parameters(config).items():
            if config[f"w_{name}"] > 0:
                requested.add((name, parameters))
    requested = sorted(requested)

    # 60 query nội bộ trùng byte với kho sẽ dùng lại vector ảnh nguồn.
    images = {image["sha256"]: image for image in gallery + queries}
    hashes = sorted(images)
    image_index = {digest: i for i, digest in enumerate(hashes)}
    vectors = {key: [] for key in requested}
    log(f"Trích xuất {len(requested)} bộ đặc trưng/tham số trên {len(images)} ảnh phân biệt.")
    for i, digest in enumerate(hashes, 1):
        image = images[digest]
        prepared = preprocess_image(image["path"])
        try:
            for name, parameters in requested:
                vectors[(name, parameters)].append(extract_feature(prepared, name, parameters))
        except ValueError as error:
            raise ValueError(f"Lỗi trích xuất tại {image['path']}: {error}") from error
        if i % 100 == 0 or i == len(hashes):
            log(f"  Đã trích xuất {i}/{len(hashes)} ảnh.")

    gallery_rows = [image_index[image["sha256"]] for image in gallery]
    query_rows = [image_index[query["sha256"]] for query in queries]
    similarities = {}
    for name, parameters in requested:
        matrix = np.stack(vectors[(name, parameters)])
        gallery_matrix = matrix[gallery_rows]
        similarities[(name, parameters)] = np.stack([
            compute_similarities(name, parameters, matrix[row], gallery_matrix) for row in query_rows
        ])
    return similarities


def run_experiment(input_dir, gallery_dir, output_path, log=print):
    started = time.perf_counter()
    log("Bước 1/3: Đọc cấu hình, 100 query và bảng điểm.")
    configs = load_configurations(input_dir / "configurations.csv")
    gallery = load_gallery(gallery_dir)
    queries = load_queries(input_dir / "queries.csv", gallery)
    grades, eligible = load_grades(input_dir / "grades.csv", queries, gallery)
    reference = prepare_reference(grades, eligible)
    log(f"Đã đọc {len(configs)} cấu hình, {len(queries)} query, {len(gallery)} ảnh kho, {int(eligible.sum())} điểm.")
    log(f"Query có IDCG=0: {int((reference['idcg'] == 0).sum())}; quy ước nDCG của các query đó bằng 0.")

    log("Bước 2/3: Trích xuất đặc trưng và chạy đúng từng cấu hình trong CSV.")
    similarities = prepare_similarities(configs, queries, gallery, log)
    results = []
    for number, config in enumerate(configs, 1):
        scores = np.zeros(grades.shape, dtype=np.float32)
        parameters = feature_parameters(config)
        for name in FEATURES:
            weight = config[f"w_{name}"]
            if weight > 0:
                scores += weight * similarities[(name, parameters[name])]
        metrics = evaluate_scores(scores, reference)
        results.append({**config, **metrics})
        if number % 500 == 0 or number == len(configs):
            log(f"  Đã đánh giá {number}/{len(configs)} cấu hình.")

    # Chỉ sắp xếp các cấu hình đã được liệt kê; không sinh/thay đổi cấu hình ở đây.
    results.sort(key=lambda row: (-row["ndcg_at_5"], -row["precision_at_5"],
                                 -row["precision_at_10"], -row["precision_at_20"], row["config_id"]))
    ranked = [{"rank": rank, **row} for rank, row in enumerate(results, 1)]

    log("Bước 3/3: Lưu một bảng tổng hợp, xếp từ tốt đến kém.")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8-sig", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=["rank"] + CONFIG_COLUMNS + METRIC_COLUMNS)
        writer.writeheader()
        writer.writerows(ranked)
    log(f"Bảng đầy đủ: {output_path.resolve()}")
    log(f"Thời gian chạy: {time.perf_counter()-started:.1f} giây.")
    return ranked


def print_table(results, show=20):
    """Terminal in gọn; bảng CSV luôn chứa đầy đủ mọi dòng và mọi tham số."""
    displayed = results if show == 0 else results[:show]
    print("\nHạng  Mã          GCH       RCH          TP   LBP   w(GCH,RCH,TP,LBP)       nDCG@5  P@5")
    print("-" * 103)
    for row in displayed:
        gch = f"{row['gch_h']}/{row['gch_s']}/{row['gch_v']}"
        rch = f"{row['rch_h']}/{row['rch_s']}/{row['rch_v']}x{row['rch_regions']}"
        weights = ",".join(f"{row[f'w_{name}']:.2f}" for name in FEATURES)
        print(f"{row['rank']:>4}  {row['config_id']:<10}  {gch:<9} {rch:<12} {row['tp_slices']:>3}  "
              f"{row['lbp_fraction']:<4}  {weights:<24} {row['ndcg_at_5']:.4f}  {row['precision_at_5']:.4f}")
    if show and len(results) > show:
        print(f"Đang hiển thị {len(displayed)}/{len(results)} dòng; dùng --show 0 để in tất cả.")
    baseline = next((row for row in results if row["config_id"] == "BASELINE"), None)
    if baseline:
        print(f"Cấu hình gốc BASELINE: hạng {baseline['rank']}; nDCG@5 = {baseline['ndcg_at_5']:.4f}.")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gallery", type=Path, default=BASE_DIR.parent / "wine_images", help="Thư mục ảnh kho.")
    parser.add_argument("--show", type=int, default=20, help="Số dòng in trên terminal; 0 = tất cả. CSV luôn có đủ.")
    args = parser.parse_args(argv)
    if args.show < 0:
        parser.error("--show không được âm.")
    try:
        results = run_experiment(BASE_DIR / "input", args.gallery, BASE_DIR / "output/summary.csv")
        print_table(results, args.show)
        return 0
    except (ValueError, OSError) as error:
        print(f"LỖI: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    raise SystemExit(main())

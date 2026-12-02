"""
Script kiểm thử truy vấn hình ảnh từ dòng lệnh (CLI Test Query)
Cho phép:
1. Chọn ảnh truy vấn (người dùng chỉ định hoặc lấy ảnh mẫu).
2. Trích xuất đặc trưng của ảnh truy vấn.
3. Hiển thị các kết quả trung gian (Bounding Box, mẫu vector GCH, RCH, TP, LBP).
4. Tìm kiếm và in Top-5 ảnh tương đồng nhất kèm theo chi tiết điểm số từng đặc trưng.
"""

import os
import sys
import argparse

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

import cv2
import numpy as np
from search_engine import WineSearchEngine
from cbir_config import feature_dimensions, IMAGES_DIR


def run_test_query(query_image_path, top_k=None, weights=None, exclude_self=True):
    print("=" * 75)
    print("    HỆ THỐNG TRUY VẤN VÀ TÌM KIẾM ẢNH TƯƠNG ĐỒNG (CBIR WINE)")
    print("=" * 75)
    
    if not os.path.exists(query_image_path):
        print(f"[X] Không tìm thấy ảnh truy vấn tại: {query_image_path}")
        return
        
    print(f"[*] Ảnh truy vấn (Query Image): {query_image_path}")
    query_filename = os.path.basename(query_image_path)
    
    engine = WineSearchEngine()
    config = engine.config
    dimensions = feature_dimensions(config)
    rch_bins = dimensions['rch'] // config['features']['rch']['regions']
    tp_slices = dimensions['tp']
    top_k = config['search']['top_k'] if top_k is None else top_k
    if not engine.is_loaded:
        print("[X] CSDL chưa có ảnh/vector hợp lệ sau khi đồng bộ.")
        return
        
    # Mặc định trọng số
    if weights is None:
        weights = config['weights'].copy()
    print(f"[*] Cấu hình: {config['name']}")
        
    print(f"[*] Trọng số kết hợp đa đặc trưng: GCH={weights['gch']:.2f}, RCH={weights['rch']:.2f}, TP={weights['tp']:.2f}, LBP={weights['lbp']:.2f}")
    print(f"[*] Top K kết quả cần tìm: {top_k}")
    
    # Thực hiện tìm kiếm
    exclude = query_filename if exclude_self else None
    search_res = engine.search(query_image_path, weights=weights, top_k=top_k, exclude_filename=exclude)
    
    q_feat = search_res['query_features']
    results = search_res['results']
    prep = q_feat['prep']
    
    print("\n" + "-" * 75)
    print(" 1. MINH HỌA CÁC KẾT QUẢ TRUNG GIAN CỦA ẢNH TRUY VẤN:")
    print("-" * 75)
    print(f"  - Kích thước ảnh gốc: {prep['image_bgr'].shape[1]}x{prep['image_bgr'].shape[0]} pixel")
    print(f"  - Bounding Box chai: B = (xmin={prep['bbox'][0]}, ymin={prep['bbox'][1]}, xmax={prep['bbox'][2]}, ymax={prep['bbox'][3]})")
    print(f"  - Chiều rộng chai: Wb = {prep['regions']['wb']} px | Chiều cao chai: Hb = {prep['regions']['hb']} px")
    ranges = ', '.join(f"Vùng {i} [{start}..{stop-1}]" for i, (start, stop) in enumerate(prep['regions']['ranges'], 1))
    print(f"  - Ranh giới {prep['regions']['count']} dải ngang: {ranges}")
    print(f"  - Diện tích đối tượng chai: {q_feat['bottle_pixels']} pixels ({q_feat['bottle_pixels']/(prep['image_bgr'].shape[0]*prep['image_bgr'].shape[1])*100:.2f}% khung ảnh)")
    
    print("\n  [+] Giá trị trích xuất mẫu của các vector đặc trưng:")
    print(f"      * GCH ({dimensions['gch']}d): 5 bin đầu = {np.round(q_feat['gch'][:5], 4)} | Tổng = {np.sum(q_feat['gch']):.2f}")
    print(f"      * RCH ({dimensions['rch']}d): 5 bin đầu Vùng 1 = {np.round(q_feat['rch'][:5], 4)} | 5 bin đầu Vùng 2 = {np.round(q_feat['rch'][rch_bins: rch_bins+5], 4)}")
    print(f"      * TP  ({tp_slices}d): 5 lát đầu (cổ chai) = {np.round(q_feat['tp'][:5], 4)} | 5 lát giữa (thân) = {np.round(q_feat['tp'][tp_slices//2:tp_slices//2+5], 4)}")
    print(f"      * LBP (256d): 5 bin đầu kết cấu nhãn = {np.round(q_feat['lbp'][:5], 4)} | Tổng = {np.sum(q_feat['lbp']):.2f}")
    
    print("\n" + "=" * 75)
    print(f" 2. KẾT QUẢ TOP {top_k} ẢNH TƯƠNG ĐỒNG NHẤT (Sắp xếp giảm dần):")
    print(f"    (Thời gian tính toán ma trận: {search_res['calc_time_ms']:.2f} ms | Tổng thời gian: {search_res['total_time_ms']:.2f} ms)")
    print(f"    Chấm {search_res.get('candidate_count', len(engine.metadata))}/{len(engine.metadata)} ảnh; "
          f"chọn {len(search_res.get('selected_clusters', []))} cụm TP.")
    print("=" * 75)
    print(f"{'Hạng':<5} | {'Tên file':<22} | {'Tương đồng':<12} | {'GCH':<7} | {'RCH':<7} | {'TP':<7} | {'LBP':<7}")
    print("-" * 75)
    
    for rank, res in enumerate(results, 1):
        print(f"{rank:<5} | {res['filename']:<22} | {res['similarity_percent']:>6.2f}%     | {res['score_gch']:>5.3f} | {res['score_rch']:>5.3f} | {res['score_tp']:>5.3f} | {res['score_lbp']:>5.3f}")
        
    print("=" * 75)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tìm kiếm ảnh chai rượu tương đồng")
    parser.add_argument("--image", type=str, default=str(IMAGES_DIR/'Champagne/champ_agr2.jpg'), help="Đường dẫn ảnh truy vấn")
    parser.add_argument("--top_k", type=int, default=None, help="Số lượng kết quả; mặc định đọc từ config.json")
    args = parser.parse_args()
    
    try:
        run_test_query(args.image, top_k=args.top_k)
    except (ValueError, OSError) as error:
        print(f'LỖI: {error}', file=sys.stderr)
        raise SystemExit(2)


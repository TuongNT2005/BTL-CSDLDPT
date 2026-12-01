"""
Module Đánh giá hiệu năng và độ chính xác của hệ thống (System Evaluation)
Thực hiện đánh giá toàn diện trên toàn bộ kho 735 ảnh:
1. Đánh giá tính nhất quán danh mục (Category Consistency) với chỉ số Precision@1, Precision@3, Precision@5.
2. Đánh giá theo nhóm tương đồng thị giác (Visual Consistency: nhóm Champagne+Spark, nhóm Port+Sherry).
3. Ma trận nhầm lẫn (Confusion Matrix) phân tích chi tiết sự giao thoa thị giác giữa các dòng rượu.
4. So sánh hiệu quả giữa từng đặc trưng riêng lẻ và mô hình kết hợp đa đặc trưng (Fusion).
"""

import os
import sys
import time
import numpy as np

if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')
if hasattr(sys.stderr, 'reconfigure'):
    sys.stderr.reconfigure(encoding='utf-8')

from database import WineDatabase
from search_engine import WineSearchEngine


def get_visual_group(category):
    """
    Quy đổi về nhóm tương đồng thị giác ngoại quan:
    - Sparkling wine (Vang sủi bọt/nổ): Champagne, Spark (cùng phom chai vai xuôi, nắp kim loại chịu áp suất).
    - Fortified wine (Vang cường hóa): Port, Sherry (cùng chai thủy tinh màu tối, thân trụ ngắn, seal cổ sẫm).
    - White wine (Vang trắng): White wine (thân thon dài, nước rượu sáng màu).
    """
    if category in ['Champagne', 'Spark']:
        return 'Sparkling Wine'
    if category in ['Port', 'Sherry']:
        return 'Fortified Wine'
    return 'White Wine'


def evaluate_system(db_path=None):
    print("=" * 80)
    print("      ĐÁNH GIÁ THỰC NGHIỆM HỆ THỐNG TÌM KIẾM ẢNH TƯƠNG ĐỒNG CHAI RƯỢU")
    print("=" * 80)
    
    if db_path is None:
        db_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "wine_database.db")
        
    engine = WineSearchEngine(db_path=db_path)
    if not engine.is_loaded:
        print("[X] CSDL rỗng! Vui lòng tạo CSDL trước.")
        return
        
    categories = ['Champagne', 'Port', 'Sherry', 'Spark', 'White wine']
    total_imgs = len(engine.metadata)
    print(f"[*] Đánh giá toàn diện trên toàn bộ {total_imgs} ảnh trong CSDL.")

    # 1. So sánh các cấu hình đặc trưng
    configs = {
        "1. Chỉ dùng GCH (Màu toàn cục)": {'gch': 1.0, 'rch': 0.0, 'tp': 0.0, 'lbp': 0.0},
        f"2. Chỉ dùng RCH (Màu {engine.config['features']['rch']['regions']} vùng)": {'gch': 0.0, 'rch': 1.0, 'tp': 0.0, 'lbp': 0.0},
        "3. Chỉ dùng TP (Dáng chai)":      {'gch': 0.0, 'rch': 0.0, 'tp': 1.0, 'lbp': 0.0},
        "4. Chỉ dùng LBP (Kết cấu nhãn)":  {'gch': 0.0, 'rch': 0.0, 'tp': 0.0, 'lbp': 1.0},
        f"5. Kết hợp {engine.config['name']}": engine.config['weights'].copy()
    }
    
    print("\n" + "=" * 80)
    print(" 1. KẾT QUẢ SO SÁNH CÁC CẤU HÌNH ĐẶC TRƯNG (TRÊN TOÀN BỘ 735 ẢNH)")
    print("=" * 80)
    print(f"{'Cấu hình đặc trưng':<35} | {'P@1 (%)':<9} | {'P@3 (%)':<9} | {'P@5 (%)':<9} | {'Thời gian':<10}")
    print("-" * 80)
    
    eval_results = {}
    for cfg_name, weights in configs.items():
        p1_list, p3_list, p5_list, time_list = [], [], [], []
        
        for idx, item in enumerate(engine.metadata):
            query_feat = {
                'gch': engine.matrices['gch'][idx],
                'rch': engine.matrices['rch'][idx],
                'tp': engine.matrices['tp'][idx],
                'lbp': engine.matrices['lbp'][idx]
            }
            t0 = time.time()
            res = engine.search(query_feat, weights=weights, top_k=5, exclude_filename=item['filename'])
            time_list.append((time.time() - t0) * 1000)
            
            cats = [r['category'] for r in res['results']]
            p1_list.append(1.0 if (len(cats) > 0 and cats[0] == item['category']) else 0.0)
            p3_list.append(sum(1 for c in cats[:3] if c == item['category']) / 3.0)
            p5_list.append(sum(1 for c in cats[:5] if c == item['category']) / 5.0)
            
        p1_avg = np.mean(p1_list) * 100
        p3_avg = np.mean(p3_list) * 100
        p5_avg = np.mean(p5_list) * 100
        t_avg = np.mean(time_list)
        
        eval_results[cfg_name] = {'P@1': p1_avg, 'P@3': p3_avg, 'P@5': p5_avg, 'time': t_avg}
        print(f"{cfg_name:<35} | {p1_avg:>7.2f}% | {p3_avg:>7.2f}% | {p5_avg:>7.2f}% | {t_avg:>6.2f} ms")

    # 2. Đánh giá tính nhất quán thị giác (Visual Consistency)
    p1_vis, p3_vis, p5_vis = [], [], []
    confusion = {c1: {c2: 0 for c2 in categories} for c1 in categories}

    for idx, item in enumerate(engine.metadata):
        query_feat = {
            'gch': engine.matrices['gch'][idx],
            'rch': engine.matrices['rch'][idx],
            'tp': engine.matrices['tp'][idx],
            'lbp': engine.matrices['lbp'][idx]
        }
        res = engine.search(query_feat, top_k=5, exclude_filename=item['filename'])
        cats = [r['category'] for r in res['results']]
        vgroups = [get_visual_group(c) for c in cats]
        target_vgroup = get_visual_group(item['category'])
        
        confusion[item['category']][cats[0]] += 1
        p1_vis.append(1.0 if (len(vgroups) > 0 and vgroups[0] == target_vgroup) else 0.0)
        p3_vis.append(sum(1 for g in vgroups[:3] if g == target_vgroup) / 3.0)
        p5_vis.append(sum(1 for g in vgroups[:5] if g == target_vgroup) / 5.0)

    print("\n" + "=" * 80)
    print(" 2. ĐÁNH GIÁ THEO NHÓM NGOẠI QUAN THỊ GIÁC (VISUAL GROUPING)")
    print("=" * 80)
    print(f"  - Precision@1 (Theo nhóm thị giác): {np.mean(p1_vis)*100:.2f}%")
    print(f"  - Precision@3 (Theo nhóm thị giác): {np.mean(p3_vis)*100:.2f}%")
    print(f"  - Precision@5 (Theo nhóm thị giác): {np.mean(p5_vis)*100:.2f}%")
    
    print("\n" + "=" * 80)
    print(" 3. MA TRẬN NHẦM LẪN TOP 1 (CONFUSION MATRIX)")
    print("=" * 80)
    header = f"{'Danh mục gốc':<14} | " + " | ".join([f"{c:<10}" for c in categories])
    print(header)
    print("-" * 80)
    for cat in categories:
        total = sum(confusion[cat].values())
        row_str = f"{cat:<14} | " + " | ".join([f"{confusion[cat][c]:>3} ({confusion[cat][c]/total*100:>4.1f}%)" for c in categories])
        print(row_str)
    print("=" * 80)


if __name__ == "__main__":
    evaluate_system()

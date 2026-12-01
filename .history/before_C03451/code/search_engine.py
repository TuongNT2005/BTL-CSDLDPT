"""
Module Công cụ tìm kiếm ảnh tương đồng (Wine CBIR Search Engine)
Thực hiện:
- Nạp ma trận đặc trưng từ CSDL SQLite vào RAM.
- Tính toán độ tương đồng cho từng loại đặc trưng bằng phép toán ma trận NumPy:
    + GCH Similarity: Giao biểu đồ màu (Histogram Intersection) trên 128 bin HSV toàn cục.
    + RCH Similarity: Trung bình cộng Histogram Intersection trên 3 dải ngang (384 bin).
    + TP Similarity: Độ tương đồng biên dạng hình học chai (Min-Max Intersection / Jaccard Profile).
    + LBP Similarity: Histogram Intersection trên 256 bin kết cấu nhãn chai.
- Kết hợp đa đặc trưng (Multi-feature Fusion) theo trọng số tùy chỉnh.
- Xếp hạng và trả về Top-K ảnh tương đồng nhất (mặc định Top-5) kèm chi tiết điểm số từng thành phần.
"""

import time
import numpy as np
from database import WineDatabase
from feature_extractor import extract_all_features


class WineSearchEngine:
    def __init__(self, db_path=None):
        self.db = WineDatabase(db_path)
        self.metadata = []
        self.matrices = {}
        self.lookup_by_id = {}
        self.lookup_by_cat_file = {}
        self.lookup_by_file = {}
        self.is_loaded = False
        self.load_index()

    def load_index(self):
        """Nạp toàn bộ vector đặc trưng và metadata từ CSDL lên RAM."""
        self.metadata, self.matrices = self.db.load_all_features_matrix()
        self.is_loaded = len(self.metadata) > 0
        
        # Xây dựng bảng băm tra cứu nhanh O(1)
        self.lookup_by_id = {}
        self.lookup_by_cat_file = {}
        self.lookup_by_file = {}
        for idx, item in enumerate(self.metadata):
            self.lookup_by_id[item['id']] = idx
            self.lookup_by_cat_file[(item['category'], item['filename'])] = idx
            if item['filename'] not in self.lookup_by_file:
                self.lookup_by_file[item['filename']] = idx

    def get_sample_features(self, category=None, filename=None, item_id=None):
        """
        Tra cứu vector đặc trưng đã nạp sẵn trong CSDL theo ID hoặc cặp (category, filename).
        Tránh phải trích xuất lại ảnh mẫu đã có trong CSDL.
        """
        if not self.is_loaded:
            self.load_index()

        idx = None
        if item_id is not None and item_id in self.lookup_by_id:
            idx = self.lookup_by_id[item_id]
        elif category is not None and filename is not None and (category, filename) in self.lookup_by_cat_file:
            idx = self.lookup_by_cat_file[(category, filename)]
        elif filename is not None and filename in self.lookup_by_file:
            idx = self.lookup_by_file[filename]

        if idx is None:
            return None

        item = self.metadata[idx]
        return {
            'idx': idx,
            'id': item['id'],
            'filename': item['filename'],
            'filepath': item['filepath'],
            'category': item['category'],
            'bbox': item['bbox'],
            'bottle_pixels': item['bottle_pixels'],
            'gch': self.matrices['gch'][idx],
            'rch': self.matrices['rch'][idx],
            'tp': self.matrices['tp'][idx],
            'lbp': self.matrices['lbp'][idx]
        }

    @staticmethod
    def calc_histogram_intersection(query_vec, matrix):
        """
        Tính độ tương đồng giao biểu đồ (Histogram Intersection):
        Sim(Q, D) = sum(min(Q_i, D_i))
        Với vector đã chuẩn hóa tổng = 1, Sim thuộc đoạn [0, 1].
        """
        return np.sum(np.minimum(matrix, query_vec), axis=1)

    @staticmethod
    def calc_rch_similarity(query_rch, rch_matrix):
        """
        Tính độ tương đồng cho biểu đồ màu theo 3 vùng (RCH):
        Sim_RCH = (Sim_vùng1 + Sim_vùng2 + Sim_vùng3) / 3
        """
        sim1 = np.sum(np.minimum(rch_matrix[:, 0:128], query_rch[0:128]), axis=1)
        sim2 = np.sum(np.minimum(rch_matrix[:, 128:256], query_rch[128:256]), axis=1)
        sim3 = np.sum(np.minimum(rch_matrix[:, 256:384], query_rch[256:384]), axis=1)
        return (sim1 + sim2 + sim3) / 3.0

    @staticmethod
    def calc_tp_similarity(query_tp, tp_matrix):
        """
        Tính độ tương đồng biên dạng dáng chai (Thickness Profile):
        Sử dụng hệ số tương đồng Min-Max (Ruzicka / Jaccard cho vector liên tục):
        Sim_TP = sum(min(Q_i, D_i)) / sum(max(Q_i, D_i))
        Phản ánh mức độ trùng khớp về độ dày và đường cong dáng chai từ nắp đến đáy.
        """
        min_sum = np.sum(np.minimum(tp_matrix, query_tp), axis=1)
        max_sum = np.sum(np.maximum(tp_matrix, query_tp), axis=1)
        max_sum = np.where(max_sum == 0, 1e-6, max_sum)
        return min_sum / max_sum

    @staticmethod
    def calc_lbp_similarity(query_lbp, lbp_matrix):
        """
        Tính độ tương đồng kết cấu nhãn chai (LBP):
        Histogram Intersection trên 256 bin của 2 vùng thân dưới.
        """
        return np.sum(np.minimum(lbp_matrix, query_lbp), axis=1)

    def search(self, query_input, weights=None, top_k=5, exclude_filename=None, exclude_id=None):
        """
        Tìm kiếm Top-K ảnh tương đồng nhất với ảnh truy vấn:
        
        Args:
            query_input: Có thể là đường dẫn file ảnh, mảng BGR, hoặc dict đặc trưng đã trích xuất sẵn.
            weights: Dict trọng số {'gch': w1, 'rch': w2, 'tp': w3, 'lbp': w4}. Mặc định: (0.15, 0.35, 0.30, 0.20)
            top_k: Số lượng ảnh cần trả về (mặc định 5 theo yêu cầu đề bài).
            exclude_filename: Tên file cần loại trừ (ví dụ khi thử nghiệm truy vấn bằng ảnh có sẵn trong CSDL).
            exclude_id: ID bản ghi cần loại trừ.
            
        Returns:
            dict chứa:
                'query_features': dict đặc trưng của ảnh truy vấn
                'results': danh sách top_k kết quả, mỗi kết quả gồm metadata và các điểm số
                'matrix_time_ms': thời gian tính toán ma trận độ tương đồng
                'calc_time_ms': thời gian tính điểm + xếp hạng + dựng danh sách kết quả
                'total_time_ms': tổng thời gian xử lý truy vấn
        """
        if not self.is_loaded:
            self.load_index()
            if not self.is_loaded:
                raise ValueError("Cơ sở dữ liệu đang trống. Hãy chạy build_database.py trước!")

        # 1. Trích xuất hoặc lấy đặc trưng ảnh truy vấn nếu chưa có
        t0 = time.perf_counter()
        if isinstance(query_input, dict) and 'gch' in query_input:
            q_feat = query_input
        else:
            q_feat = extract_all_features(query_input)
            
        # 2. Chuẩn hóa trọng số
        if weights is None:
            weights = {'gch': 0.15, 'rch': 0.35, 'tp': 0.30, 'lbp': 0.20}
        total_w = sum(weights.values())
        if total_w <= 0:
            total_w = 1.0
        w_gch = weights.get('gch', 0.0) / total_w
        w_rch = weights.get('rch', 0.0) / total_w
        w_tp = weights.get('tp', 0.0) / total_w
        w_lbp = weights.get('lbp', 0.0) / total_w

        # 3. Tính toán độ tương đồng ma trận (chỉ tính khi trọng số > 0 để tối ưu tốc độ)
        t_calc_start = time.perf_counter()
        num_items = len(self.metadata)
        if num_items == 0:
            return {
                'query_features': q_feat,
                'results': [],
                'matrix_time_ms': 0.0,
                'calc_time_ms': 0.0,
                'total_time_ms': 0.0
            }

        sim_total = np.zeros(num_items, dtype=np.float32)

        if w_gch > 0:
            sim_gch = self.calc_histogram_intersection(q_feat['gch'], self.matrices['gch'])
            sim_total += w_gch * sim_gch
        else:
            sim_gch = np.zeros(num_items, dtype=np.float32)

        if w_rch > 0:
            sim_rch = self.calc_rch_similarity(q_feat['rch'], self.matrices['rch'])
            sim_total += w_rch * sim_rch
        else:
            sim_rch = np.zeros(num_items, dtype=np.float32)

        if w_tp > 0:
            sim_tp = self.calc_tp_similarity(q_feat['tp'], self.matrices['tp'])
            sim_total += w_tp * sim_tp
        else:
            sim_tp = np.zeros(num_items, dtype=np.float32)

        if w_lbp > 0:
            sim_lbp = self.calc_lbp_similarity(q_feat['lbp'], self.matrices['lbp'])
            sim_total += w_lbp * sim_lbp
        else:
            sim_lbp = np.zeros(num_items, dtype=np.float32)

        t_matrix_end = time.perf_counter()

        # 4. Sắp xếp giảm dần và lấy Top-K
        # Khi số ứng viên lớn hơn top_k, dùng np.argpartition để tối ưu phân hoạch
        cand_count = min(top_k + (2 if (exclude_filename or exclude_id is not None) else 0), num_items)
        if cand_count < num_items:
            partitioned_idx = np.argpartition(-sim_total, cand_count - 1)[:cand_count]
            sorted_indices = partitioned_idx[np.argsort(-sim_total[partitioned_idx])]
        else:
            sorted_indices = np.argsort(-sim_total)
        
        results = []
        for idx in sorted_indices:
            item = self.metadata[idx]
            if exclude_id is not None and item['id'] == exclude_id:
                continue
            if exclude_filename and item['filename'] == exclude_filename:
                continue
                
            results.append({
                'id': item['id'],
                'filename': item['filename'],
                'filepath': item['filepath'],
                'category': item['category'],
                'bbox': item['bbox'],
                'score_total': float(sim_total[idx]),
                'score_gch': float(sim_gch[idx]),
                'score_rch': float(sim_rch[idx]),
                'score_tp': float(sim_tp[idx]),
                'score_lbp': float(sim_lbp[idx]),
                'similarity_percent': round(float(sim_total[idx]) * 100, 2)
            })
            
            if len(results) >= top_k:
                break

        t_end = time.perf_counter()
        
        return {
            'query_features': q_feat,
            'results': results,
            'matrix_time_ms': (t_matrix_end - t_calc_start) * 1000.0,
            'calc_time_ms': (t_end - t_calc_start) * 1000.0,
            'total_time_ms': (t_end - t0) * 1000.0
        }


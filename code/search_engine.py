"""
Module Công cụ tìm kiếm ảnh tương đồng (Wine CBIR Search Engine)
Thực hiện:
- Nạp ma trận đặc trưng từ CSDL SQLite vào RAM.
- Tính toán độ tương đồng cho từng loại đặc trưng bằng phép toán ma trận NumPy:
    + GCH Similarity: Giao histogram HSV toàn cục.
    + RCH Similarity: Trung bình giao histogram của các vùng đã cấu hình.
    + TP Similarity: Độ tương đồng biên dạng hình học chai (Min-Max Intersection / Jaccard Profile).
    + LBP Similarity: Histogram Intersection trên 256 bin kết cấu nhãn chai.
- Kết hợp đa đặc trưng (Multi-feature Fusion) theo trọng số tùy chỉnh.
- Xếp hạng và trả về Top-K ảnh tương đồng nhất (mặc định Top-5) kèm chi tiết điểm số từng thành phần.
"""

import time
import numpy as np
import hashlib
from pathlib import Path
from database import WineDatabase
from feature_extractor import extract_all_features
from cbir_config import (load_config, validate_config, feature_dimensions, feature_signature,
                         DATABASE_PATH, IMAGES_DIR)
from database_sync import ensure_database


class WineSearchEngine:
    def __init__(self, db_path=None, config=None, images_root_dir=None, progress=print):
        self.config = load_config() if config is None else validate_config(config)
        self.dimensions = feature_dimensions(self.config)
        self.db_path = db_path or DATABASE_PATH
        self.database_status = ensure_database(self.config, self.db_path, images_root_dir or IMAGES_DIR, progress)
        self.db = WineDatabase(self.db_path, self.config)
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

        # Dùng cùng thứ tự hòa điểm theo SHA-256 như chương trình thực nghiệm.
        project_root = Path(__file__).resolve().parent.parent
        def image_key(item):
            path = project_root / item['filepath']
            return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else item['filename']
        order = sorted(range(len(self.metadata)), key=lambda index: image_key(self.metadata[index]))
        self.metadata = [self.metadata[index] for index in order]
        self.matrices = {name: matrix[order] for name, matrix in self.matrices.items()}
        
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
            'feature_signature': feature_signature(self.config),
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

    def calc_rch_similarity(self, query_rch, rch_matrix):
        """
        Trung bình histogram intersection trên số vùng RCH của config hiện tại.
        """
        intersections = np.minimum(rch_matrix, query_rch)
        region_count = self.config['features']['rch']['regions']
        regions = intersections.reshape(len(rch_matrix), region_count, -1)
        return regions.sum(axis=2).mean(axis=1)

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
        Histogram Intersection trên 256 bin của vùng dưới chai đã cấu hình.
        """
        return np.sum(np.minimum(lbp_matrix, query_lbp), axis=1)

    def search(self, query_input, weights=None, top_k=None, exclude_filename=None, exclude_id=None):
        """
        Tìm kiếm Top-K ảnh tương đồng nhất với ảnh truy vấn:
        
        Args:
            query_input: Có thể là đường dẫn file ảnh, mảng BGR, hoặc dict đặc trưng đã trích xuất sẵn.
            weights: Mặc định lấy từ config.json; có thể truyền để thử trực tiếp.
            top_k: Số lượng ảnh cần trả về; None sẽ dùng giá trị trong config.json.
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
                raise ValueError("CSDL chưa có ảnh/vector hợp lệ sau khi đồng bộ.")

        # 1. Trích xuất hoặc lấy đặc trưng ảnh truy vấn nếu chưa có
        t0 = time.perf_counter()
        if isinstance(query_input, dict) and 'gch' in query_input:
            q_feat = query_input
        else:
            q_feat = extract_all_features(query_input, self.config)
        if q_feat.get('feature_signature', feature_signature(self.config)) != feature_signature(self.config):
            raise ValueError('Vector query thuộc cấu hình khác; cần trích xuất lại.')
        for name, size in self.dimensions.items():
            if np.shape(q_feat.get(name)) != (size,) or not np.isfinite(q_feat[name]).all():
                raise ValueError(f"Vector query {name} phải có {size} chiều; hãy trích xuất lại bằng cấu hình hiện tại.")
        top_k = self.config['search']['top_k'] if top_k is None else top_k
        if not isinstance(top_k, int) or top_k < 1:
            raise ValueError("top_k phải là số nguyên dương.")
            
        # 2. Chuẩn hóa trọng số
        if weights is None:
            weights = self.config['weights'].copy()
        weights = {name: float(weights.get(name, 0.0)) for name in self.dimensions}
        if any(not np.isfinite(weight) or weight < 0 for weight in weights.values()) or sum(weights.values()) <= 0:
            raise ValueError("Trọng số phải hữu hạn, không âm và có tổng lớn hơn 0.")
        total_w = sum(weights.values())
        w_gch = weights.get('gch', 0.0) / total_w
        w_rch = weights.get('rch', 0.0) / total_w
        w_tp = weights.get('tp', 0.0) / total_w
        w_lbp = weights.get('lbp', 0.0) / total_w

        # 3. Tính điểm thành phần để minh họa; trọng số 0 chỉ loại đóng góp vào tổng.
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

        sim_gch = self.calc_histogram_intersection(q_feat['gch'], self.matrices['gch'])
        sim_rch = self.calc_rch_similarity(q_feat['rch'], self.matrices['rch'])
        sim_tp = self.calc_tp_similarity(q_feat['tp'], self.matrices['tp'])
        sim_lbp = self.calc_lbp_similarity(q_feat['lbp'], self.matrices['lbp'])
        sim_total += w_gch * sim_gch
        sim_total += w_rch * sim_rch
        sim_total += w_tp * sim_tp
        sim_total += w_lbp * sim_lbp

        t_matrix_end = time.perf_counter()

        # 4. Sắp xếp giảm dần và lấy Top-K
        # Lọc tự khớp trước khi xếp hạng; stable giữ thứ tự SHA khi hòa điểm.
        eligible = np.array([(exclude_id is None or item['id'] != exclude_id)
                             and (not exclude_filename or item['filename'] != exclude_filename)
                             for item in self.metadata])
        candidates = np.flatnonzero(eligible)
        sorted_indices = candidates[np.argsort(-sim_total[candidates], kind='stable')][:top_k]
        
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


"""
Module Công cụ tìm kiếm ảnh tương đồng (Wine CBIR Search Engine)
Thực hiện:
    - Nạp các đại diện TP; chọn các cụm gần nhất bằng khoảng cách TP min-max.
    - Chỉ đọc bốn vector của các ảnh ứng viên từ SQLite khi truy vấn.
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
import sqlite3
from pathlib import Path
from database import WineDatabase
from feature_extractor import extract_all_features
from cbir_config import (load_config, validate_config, feature_dimensions,
                         DATABASE_PATH)
from tp_clustering import tp_similarity, load_tp_index


class WineSearchEngine:
    def __init__(self, db_path=None, config=None):
        self.config = load_config() if config is None else validate_config(config)
        self.dimensions = feature_dimensions(self.config)
        self.db_path = db_path or DATABASE_PATH
        self.db = WineDatabase(self.db_path, self.config, read_only=True)
        self.metadata = []
        self.cluster_index = None
        self.lookup_by_id = {}
        self.lookup_by_file = {}
        self.is_loaded = False
        self.load_index()

    def load_index(self):
        """Chỉ giữ thông tin ảnh và chỉ mục cụm; đọc vector ứng viên khi truy vấn."""
        try:
            self.metadata = self.db.load_metadata()
            if not self.metadata:
                raise ValueError('CSDL rỗng. Hãy chạy cap_nhat_du_lieu.bat.')
            if self.config['clustering']['enabled']:
                self.cluster_index = load_tp_index(self.db)
        except sqlite3.DatabaseError as error:
            raise ValueError('CSDL không hợp lệ. Hãy chạy cap_nhat_du_lieu.bat.') from error
        self.is_loaded = True

        # Dùng cùng thứ tự hòa điểm theo SHA-256 như chương trình thực nghiệm.
        project_root = Path(__file__).resolve().parent.parent
        def image_key(item):
            path = project_root / item['filepath']
            return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else item['filename']
        order = sorted(range(len(self.metadata)), key=lambda index: image_key(self.metadata[index]))
        self.metadata = [self.metadata[index] for index in order]
        self.rank_by_id = {item['id']: row for row, item in enumerate(self.metadata)}
        
        # Xây dựng bảng băm tra cứu nhanh O(1)
        self.lookup_by_id = {}
        self.lookup_by_file = {}
        for idx, item in enumerate(self.metadata):
            self.lookup_by_id[item['id']] = idx
            if item['filename'] not in self.lookup_by_file:
                self.lookup_by_file[item['filename']] = idx

    @property
    def matrices(self):
        """Tương thích công cụ cũ: chỉ nạp toàn kho khi công cụ yêu cầu rõ ràng.

        Luồng search không dùng thuộc tính này và không giữ bốn ma trận toàn kho.
        """
        metadata, matrices = self.db.load_all_features_matrix()
        positions = {item['id']: row for row, item in enumerate(metadata)}
        order = [positions[item['id']] for item in self.metadata]
        return {name: matrix[order] for name, matrix in matrices.items()}

    def get_sample_features(self, filename=None, item_id=None):
        """
        Tra cứu vector đã lưu trong CSDL theo ID hoặc tên tệp duy nhất.
        Tránh phải trích xuất lại ảnh mẫu đã có trong CSDL.
        """
        if not self.is_loaded:
            self.load_index()

        idx = None
        if item_id is not None and item_id in self.lookup_by_id:
            idx = self.lookup_by_id[item_id]
        elif filename is not None and filename in self.lookup_by_file:
            idx = self.lookup_by_file[filename]

        if idx is None:
            return None

        item = self.metadata[idx]
        _, matrices = self.db.load_features_by_ids([item['id']])
        return {
            'idx': idx,
            'id': item['id'],
            'filename': item['filename'],
            'filepath': item['filepath'],
            'cluster_id': item['cluster_id'],
            'bbox': item['bbox'],
            'bottle_pixels': item['bottle_pixels'],
            'gch': matrices['gch'][0],
            'rch': matrices['rch'][0],
            'tp': matrices['tp'][0],
            'lbp': matrices['lbp'][0]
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
        return tp_similarity(query_tp, tp_matrix)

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
                raise ValueError("CSDL chưa có ảnh/vector hợp lệ. Hãy chạy cap_nhat_du_lieu.bat.")

        # 1. Trích xuất hoặc lấy đặc trưng ảnh truy vấn nếu chưa có
        t0 = time.perf_counter()
        if isinstance(query_input, dict) and 'gch' in query_input:
            q_feat = query_input
        else:
            q_feat = extract_all_features(query_input, self.config)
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

        # 3. Chọn cụm trước, rồi chỉ đọc vector của các ứng viên từ SQLite.
        retrieval_start = time.perf_counter()
        excluded_ids = set()
        if exclude_id in self.lookup_by_id:
            excluded_ids.add(exclude_id)
        if exclude_filename in self.lookup_by_file:
            excluded_ids.add(self.metadata[self.lookup_by_file[exclude_filename]]['id'])
        selected_clusters = []
        if self.cluster_index is not None:
            selected_clusters = self.cluster_index.select_clusters(
                q_feat['tp'], max(self.config['clustering']['minimum_candidates'], top_k),
                excluded_ids)
            candidate_metadata, matrices = self.db.load_features_by_clusters(selected_clusters, excluded_ids)
        else:
            candidate_metadata, matrices = self.db.load_all_features_matrix(excluded_ids=excluded_ids)

        # Cùng quy tắc hòa điểm SHA-256 với chương trình thực nghiệm cũ.
        order = sorted(range(len(candidate_metadata)),
                       key=lambda row: self.rank_by_id[candidate_metadata[row]['id']])
        candidate_metadata = [candidate_metadata[row] for row in order]
        matrices = {name: matrix[order] for name, matrix in matrices.items()}
        retrieval_end = time.perf_counter()

        # 4. Giữ nguyên công thức của bốn đặc trưng và trọng số.
        t_calc_start = time.perf_counter()
        num_items = len(candidate_metadata)
        if num_items == 0:
            return {
                'query_features': q_feat,
                'results': [],
                'matrix_time_ms': 0.0,
                'calc_time_ms': 0.0,
                'total_time_ms': (time.perf_counter() - t0) * 1000,
                'retrieval_time_ms': (retrieval_end - retrieval_start) * 1000,
                'candidate_count': 0,
                'selected_clusters': selected_clusters
            }

        sim_total = np.zeros(num_items, dtype=np.float32)

        sim_gch = self.calc_histogram_intersection(q_feat['gch'], matrices['gch'])
        sim_rch = self.calc_rch_similarity(q_feat['rch'], matrices['rch'])
        sim_tp = self.calc_tp_similarity(q_feat['tp'], matrices['tp'])
        sim_lbp = self.calc_lbp_similarity(q_feat['lbp'], matrices['lbp'])
        sim_total += w_gch * sim_gch
        sim_total += w_rch * sim_rch
        sim_total += w_tp * sim_tp
        sim_total += w_lbp * sim_lbp

        t_matrix_end = time.perf_counter()

        # 5. Ảnh tự khớp đã được loại trước khi đếm và đọc ứng viên.
        sorted_indices = np.argsort(-sim_total, kind='stable')[:top_k]
        
        results = []
        for idx in sorted_indices:
            item = candidate_metadata[idx]
            if exclude_id is not None and item['id'] == exclude_id:
                continue
            if exclude_filename and item['filename'] == exclude_filename:
                continue
                
            results.append({
                'id': item['id'],
                'filename': item['filename'],
                'filepath': item['filepath'],
                'cluster_id': item['cluster_id'],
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
            'total_time_ms': (t_end - t0) * 1000.0,
            'retrieval_time_ms': (retrieval_end - retrieval_start) * 1000.0,
            'candidate_count': num_items,
            'selected_clusters': selected_clusters,
            'search_mode': 'tp_clusters' if self.cluster_index is not None else 'full_scan'
        }


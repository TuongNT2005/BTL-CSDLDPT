from __future__ import annotations

import numpy as np

from .common import StudyError


class Evaluator:
    """Full-reference, graded nDCG; fixed P@k denominator; deterministic score ties."""

    def __init__(self, grades, eligible, query_ids, sources, candidate_ids):
        self.grades = np.asarray(grades)
        self.eligible = np.asarray(eligible, dtype=bool)
        self.query_ids = list(query_ids)
        self.sources = list(sources)
        self.candidate_ids = list(candidate_ids)
        if self.grades.shape != self.eligible.shape or self.grades.ndim != 2:
            raise StudyError("Ma trận điểm và ứng viên không cùng kích thước.")
        if self.grades.shape != (len(query_ids), len(candidate_ids)) or not len(query_ids):
            raise StudyError("Kích thước dữ liệu đánh giá không hợp lệ.")
        if len(sources) != len(query_ids) or not self.eligible.any(axis=1).all():
            raise StudyError("Mỗi truy vấn cần nguồn và ít nhất một ảnh ứng viên.")
        if not np.isin(self.grades[self.eligible], [0, 1, 2, 3]).all():
            raise StudyError("Bộ tham chiếu chưa đầy đủ hoặc có điểm ngoài 0..3.")
        self.relevant_counts = ((self.grades >= 2) & self.eligible).sum(axis=1)
        # Identity tie order is independent of folder/category or CSV insertion order.
        self.id_order = np.argsort(np.asarray(self.candidate_ids), kind="stable")
        self.discount = 1 / np.log2(np.arange(2, 7))
        ideal = np.sort(np.where(self.eligible, self.grades, -1), axis=1)[:, ::-1][:, :5]
        self.idcg = ((2.0 ** np.maximum(ideal, 0) - 1) * self.discount[:ideal.shape[1]]).sum(axis=1)

    def evaluate(self, scores, details=False):
        scores = np.asarray(scores)
        if scores.shape != self.grades.shape or not np.isfinite(scores).all():
            raise StudyError("Điểm tìm kiếm không hữu hạn hoặc sai kích thước.")
        ordered = np.where(self.eligible[:, self.id_order], scores[:, self.id_order], -np.inf)
        ranking = self.id_order[np.argsort(-ordered, axis=1, kind="stable")]
        ranked_grades = np.take_along_axis(self.grades, ranking, axis=1)
        ranked_valid = np.take_along_axis(self.eligible, ranking, axis=1)
        top = np.where(ranked_valid[:, :5], ranked_grades[:, :5], 0)
        dcg = ((2.0 ** top - 1) * self.discount[:top.shape[1]]).sum(axis=1)
        ndcg = np.divide(dcg, self.idcg, out=np.zeros_like(dcg), where=self.idcg > 0)
        ndcg = np.clip(ndcg, 0, 1)
        values = {"ndcg@5": ndcg}
        for k in (5, 10, 20):
            values[f"p@{k}"] = ((ranked_grades[:, :k] >= 2) & ranked_valid[:, :k]).sum(axis=1) / k
        summary = {name: float(v.mean()) for name, v in values.items()}
        summary.update(query_count=len(self.query_ids), zero_idcg_queries=int((self.idcg == 0).sum()),
                       fewer_than_5_relevant_queries=int((self.relevant_counts < 5).sum()))
        if not details:
            return summary
        per_query = []
        top_rows = []
        for i, qid in enumerate(self.query_ids):
            per_query.append({"query_id": qid, "source_type": self.sources[i],
                              **{name: float(v[i]) for name, v in values.items()},
                              "relevant_count": int(self.relevant_counts[i]), "idcg@5": float(self.idcg[i]),
                              "max_possible_p@5": min(5, int(self.relevant_counts[i])) / 5})
            for rank, j in enumerate(ranking[i, :20], 1):
                if self.eligible[i, j]:
                    top_rows.append({"query_id": qid, "rank": rank, "candidate_id": self.candidate_ids[j],
                                     "algorithm_score": float(scores[i, j]), "reference_grade": int(self.grades[i, j])})
        by_source = {}
        for source in sorted(set(self.sources)):
            selected = np.asarray(self.sources) == source
            by_source[source] = {name: float(v[selected].mean()) for name, v in values.items()}
            by_source[source]["query_count"] = int(selected.sum())
        summary["by_source"] = by_source
        return summary, per_query, top_rows

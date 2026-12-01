"""Tính nDCG@5 và P@5/10/20 từ điểm tham chiếu 0–3."""
import numpy as np

METRIC_COLUMNS = ["ndcg_at_5", "precision_at_5", "precision_at_10", "precision_at_20"]


def prepare_reference(grades, eligible):
    """IDCG lấy từ toàn kho, tính một lần vì mọi cấu hình dùng cùng bộ điểm."""
    if grades.shape != eligible.shape or grades.ndim != 2 or not grades.size:
        raise ValueError("Ma trận điểm và mặt nạ ứng viên phải có cùng kích thước, khác rỗng.")
    if not eligible.any(axis=1).all() or not np.isin(grades[eligible], [0, 1, 2, 3]).all():
        raise ValueError("Mỗi query cần ứng viên và đủ điểm tham chiếu 0–3.")
    discount = 1 / np.log2(np.arange(2, 7))
    ideal = np.sort(np.where(eligible, grades, -1), axis=1)[:, ::-1][:, :5]
    ideal_gain = 2.0 ** np.maximum(ideal, 0) - 1
    idcg = (ideal_gain * discount[:ideal.shape[1]]).sum(axis=1)
    return {"grades": grades, "eligible": eligible, "discount": discount, "idcg": idcg}


def evaluate_scores(scores, reference):
    grades, eligible = reference["grades"], reference["eligible"]
    if scores.shape != grades.shape or not np.isfinite(scores).all():
        raise ValueError("Điểm thuật toán sai kích thước hoặc không hữu hạn.")

    # Đẩy ảnh tự khớp xuống cuối TRƯỚC khi xếp hạng.
    masked_scores = np.where(eligible, scores, -np.inf)
    ranking = np.argsort(-masked_scores, axis=1, kind="stable")
    ranked_grades = np.take_along_axis(grades, ranking, axis=1)
    ranked_valid = np.take_along_axis(eligible, ranking, axis=1)

    # nDCG dùng đầy đủ bốn mức: gain = 2^grade - 1.
    top_grades = np.where(ranked_valid[:, :5], ranked_grades[:, :5], 0)
    gains = 2.0 ** top_grades - 1
    dcg = (gains * reference["discount"][:top_grades.shape[1]]).sum(axis=1)
    idcg = reference["idcg"]
    ndcg = np.divide(dcg, idcg, out=np.zeros_like(dcg), where=idcg > 0)
    result = {"ndcg_at_5": float(np.clip(ndcg, 0, 1).mean())}

    # P@k xem điểm 2 hoặc 3 là phù hợp; mẫu số luôn bằng k.
    for k in (5, 10, 20):
        relevant = (ranked_grades[:, :k] >= 2) & ranked_valid[:, :k]
        result[f"precision_at_{k}"] = float((relevant.sum(axis=1) / k).mean())
    return result

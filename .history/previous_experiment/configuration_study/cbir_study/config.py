from __future__ import annotations

from fractions import Fraction
from pathlib import Path
import math

from .common import StudyError, fingerprint, read_json

STUDY_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = STUDY_ROOT.parent
FEATURES = ("gch", "rch", "tp", "lbp")


def positive_int(value, name):
    if type(value) is not int or value <= 0:
        raise StudyError(f"{name} phải là số nguyên dương.")
    return value


def validate_feature(kind, parameters):
    allowed = {"gch": {"hsv_bins"}, "rch": {"hsv_bins", "regions"}, "tp": {"slices"}, "lbp": {"lower_fraction"}}
    if kind not in allowed or not isinstance(parameters, dict) or set(parameters) != allowed[kind]:
        raise StudyError(f"Tham số không hợp lệ cho {kind}: {parameters}")
    if kind in ("gch", "rch"):
        bins = parameters["hsv_bins"]
        if not isinstance(bins, list) or len(bins) != 3:
            raise StudyError("hsv_bins cần ba số nguyên dương.")
        for axis, value, limit in zip("HSV", bins, (180, 256, 256)):
            if positive_int(value, f"bin {axis}") > limit:
                raise StudyError(f"Số bin {axis} không được vượt {limit}.")
        if math.prod(bins) > 65536:
            raise StudyError("Histogram quá lớn; giới hạn 65536 bin.")
    if kind == "rch":
        positive_int(parameters["regions"], "regions")
    if kind == "tp":
        positive_int(parameters["slices"], "slices")
    if kind == "lbp":
        fraction = parameters["lower_fraction"]
        if not isinstance(fraction, list) or len(fraction) != 2:
            raise StudyError("lower_fraction cần [tử số, mẫu số].")
        numerator, denominator = fraction
        positive_int(numerator, "Tử số ROI")
        positive_int(denominator, "Mẫu số ROI")
        if numerator > denominator:
            raise StudyError("ROI phải thuộc khoảng (0, 1].")
    return parameters


def dimension(kind, parameters):
    validate_feature(kind, parameters)
    if kind in ("gch", "rch"):
        return math.prod(parameters["hsv_bins"]) * (parameters["regions"] if kind == "rch" else 1)
    return parameters["slices"] if kind == "tp" else 256


def validate_weights(weights):
    if not isinstance(weights, dict) or set(weights) != set(FEATURES):
        raise StudyError("weights cần đủ gch, rch, tp, lbp.")
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 for v in weights.values()):
        raise StudyError("Trọng số phải hữu hạn và không âm.")
    total = sum(weights.values())
    if total <= 0:
        raise StudyError("Tổng trọng số phải lớn hơn 0.")
    return {kind: float(weights[kind] / total) for kind in FEATURES}


def validate_profile(profile):
    if not isinstance(profile, dict) or profile.get('schema_version') != 1:
        raise StudyError('schema_version của cấu hình phải bằng 1.')
    prep = profile.get("preprocessing", {})
    if set(prep) != {"white_threshold", "close_kernel"}:
        raise StudyError("Cấu hình tiền xử lý cần white_threshold và close_kernel.")
    if not 1 <= positive_int(prep["white_threshold"], "white_threshold") <= 255:
        raise StudyError("white_threshold cần nằm trong 1..255.")
    if positive_int(prep["close_kernel"], "close_kernel") % 2 != 1:
        raise StudyError("close_kernel phải là số lẻ.")
    if set(profile.get("features", {})) != set(FEATURES):
        raise StudyError("Cấu hình phải có đủ bốn bộ đặc trưng.")
    for kind in FEATURES:
        validate_feature(kind, profile["features"][kind])
    profile['weights'] = validate_weights(profile.get("weights"))
    expected = {"histogram": "intersection", "rch": "mean_regional_intersection", "tp": "min_max"}
    if profile.get("similarity") != expected:
        raise StudyError("Phiên bản này chỉ hỗ trợ histogram intersection và TP min-max như mã gốc.")
    evaluation = profile.get("evaluation", {})
    if evaluation.get("primary") != "ndcg@5" or evaluation.get("gain") != "exp2_minus_1":
        raise StudyError("Chỉ số chính cần là ndcg@5 với gain 2^grade-1.")
    if evaluation.get("relevant_threshold") != 2 or evaluation.get("cutoffs") != [5, 10, 20]:
        raise StudyError("Quy ước đánh giá: ngưỡng 2 và cutoffs [5,10,20].")
    if evaluation.get("zero_idcg") != "score_zero_and_report":
        raise StudyError("Cần quy ước rõ xử lý IDCG bằng 0.")
    return profile


def load_profile(path):
    return validate_profile(read_json(Path(path)))


def weight_grid(step):
    try:
        fraction = Fraction(str(step))
    except (ValueError, ZeroDivisionError) as exc:
        raise StudyError("weight_step không hợp lệ.") from exc
    if fraction <= 0 or fraction > 1 or (1 / fraction).denominator != 1:
        raise StudyError("weight_step phải chia hết 1, ví dụ 0.1 hoặc 0.05.")
    units = int(1 / fraction)
    if units > 100:
        raise StudyError("weight_step tối thiểu là 0.01.")
    for a in range(units + 1):
        for b in range(units - a + 1):
            for c in range(units - a - b + 1):
                yield dict(zip(FEATURES, (a / units, b / units, c / units, (units-a-b-c) / units)))


def load_search(path, baseline):
    search = read_json(Path(path))
    if set(search.get("features", {})) != set(FEATURES):
        raise StudyError("Không gian thử cần đủ bốn đặc trưng.")
    for kind in FEATURES:
        values = search["features"][kind]
        if not isinstance(values, list) or not values:
            raise StudyError(f"Thiếu cấu hình thử {kind}.")
        for value in values:
            validate_feature(kind, value)
        if len({fingerprint(value) for value in values}) != len(values):
            raise StudyError(f"Lặp cấu hình {kind}.")
    next(weight_grid(search.get("weight_step", 0)))
    if type(search.get("coordinate_rounds")) is not int or not 0 <= search["coordinate_rounds"] <= 10:
        raise StudyError("coordinate_rounds phải trong 0..10.")
    positive_int(search.get("shortlist_per_feature"), "shortlist_per_feature")
    return search

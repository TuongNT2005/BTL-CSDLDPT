from __future__ import annotations

from pathlib import Path
import time

import numpy as np

from .common import StudyError, fingerprint
from .config import FEATURES, dimension
from .features import atomic_npz, extract, implementation_key, prepare_image, similarities, validate_vectors


def variant_key(kind, parameters):
    return fingerprint({"kind": kind, "parameters": parameters})


class FeatureBank:
    def __init__(self, project, state, preprocessing, cache_dir, log=print):
        self.project = Path(project)
        self.state = state
        self.preprocessing = preprocessing
        self.cache = Path(cache_dir)
        self.log = log
        self.records = {}
        for row in state["gallery"] + state["queries"]:
            self.records.setdefault(row["sha256"], row)
        self.hashes = sorted(self.records)
        self.index = {digest: i for i, digest in enumerate(self.hashes)}
        self.pack_key = fingerprint(self.hashes)
        self.impl_key = implementation_key()
        self.matrices = {}
        self.statistics = {"unique_images": len(self.hashes), "feature_cache_hits": 0, "feature_cache_misses": 0}

    def cache_key(self, kind, parameters):
        return fingerprint({"pack": self.pack_key, "kind": kind, "parameters": parameters,
                            "preprocessing": self.preprocessing, "implementation": self.impl_key})

    def ensure(self, variants):
        missing = []
        for kind in FEATURES:
            for parameters in variants[kind]:
                key = variant_key(kind, parameters)
                if key in self.matrices:
                    continue
                cache_key = self.cache_key(kind, parameters)
                path = self.cache / "features" / f"{cache_key}.npz"
                if path.exists():
                    try:
                        with np.load(path, allow_pickle=False) as stored:
                            if str(stored["key"].item()) != cache_key:
                                raise StudyError(f"Sai khóa cache {path}")
                            matrix = stored["vectors"]
                        validate_vectors(kind, parameters, matrix)
                        if len(matrix) != len(self.hashes):
                            raise StudyError(f"Sai số ảnh trong cache {path}")
                    except (OSError, ValueError, KeyError) as exc:
                        raise StudyError(f"Cache vector hỏng: {path}; xóa tệp này rồi chạy lại.") from exc
                    self.matrices[key] = matrix
                    self.statistics["feature_cache_hits"] += 1
                else:
                    missing.append((kind, parameters, key, cache_key, path))
                    self.matrices[key] = np.empty((len(self.hashes), dimension(kind, parameters)), dtype=np.float32)
                    self.statistics["feature_cache_misses"] += 1
        if not missing:
            return
        self.log(f"Trích xuất {len(missing)} cấu hình trên {len(self.hashes)} ảnh phân biệt; dùng lại ảnh nội bộ trùng byte.")
        started = time.perf_counter()
        for i, digest in enumerate(self.hashes):
            record = self.records[digest]
            try:
                prepared = prepare_image(self.project / record["path"], self.preprocessing, self.cache, digest)
                for kind, parameters, key, _, _ in missing:
                    self.matrices[key][i] = extract(kind, parameters, prepared)
            except (OSError, StudyError) as exc:
                raise StudyError(f"Lỗi tại {record['path']}: {exc}") from exc
            if (i+1) % 50 == 0 or i+1 == len(self.hashes):
                self.log(f"  {i+1}/{len(self.hashes)} ảnh ({time.perf_counter()-started:.1f}s)")
        for kind, parameters, key, cache_key, path in missing:
            validate_vectors(kind, parameters, self.matrices[key])
            atomic_npz(path, key=np.array(cache_key), vectors=self.matrices[key])

    def scores(self, kind, parameters, queries):
        key = variant_key(kind, parameters)
        if key not in self.matrices:
            raise StudyError(f"Chưa trích xuất cấu hình {kind}: {parameters}")
        query_hashes = [q["sha256"] for q in queries]
        gallery_hashes = [g["sha256"] for g in self.state["gallery"]]
        score_key = fingerprint({"features": self.cache_key(kind, parameters), "queries": query_hashes,
                                 "gallery": gallery_hashes, "score_code": Path(__file__).read_text(encoding="utf-8")})
        path = self.cache / "scores" / f"{score_key}.npz"
        shape = (len(queries), len(gallery_hashes))
        if path.exists():
            try:
                with np.load(path, allow_pickle=False) as stored:
                    if str(stored["key"].item()) != score_key:
                        raise StudyError(f"Sai khóa cache {path}")
                    result = stored["scores"]
                if result.shape != shape or not np.isfinite(result).all():
                    raise StudyError(f"Cache điểm không hợp lệ: {path}")
                return result
            except (OSError, ValueError, KeyError) as exc:
                raise StudyError(f"Cache điểm hỏng: {path}") from exc
        matrix = self.matrices[key]
        gallery = matrix[[self.index[digest] for digest in gallery_hashes]]
        result = np.stack([similarities(kind, parameters, matrix[self.index[digest]], gallery) for digest in query_hashes])
        atomic_npz(path, key=np.array(score_key), scores=result)
        return result


def all_variants(baseline, search=None):
    result = {}
    for kind in FEATURES:
        values = [baseline["features"][kind]] + (search["features"][kind] if search else [])
        result[kind] = list({variant_key(kind, value): value for value in values}.values())
    return result


def fuse(component_scores, weights):
    result = np.zeros_like(component_scores["gch"], dtype=np.float32)
    for kind in FEATURES:
        result += weights[kind] * component_scores[kind]
    return result

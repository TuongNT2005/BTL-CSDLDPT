from __future__ import annotations

import importlib
from pathlib import Path
import random
import sys

import cv2
import numpy as np

from .bank import fuse
from .common import StudyError, file_sha
from .config import FEATURES
from .features import extract, prepare_image, similarities


def check_legacy(project, state, baseline, samples=12):
    if samples < 2:
        raise StudyError('parity cần ít nhất hai ảnh để so sánh độ tương đồng.')
    code_dir = Path(project) / 'code'
    if not (code_dir / 'feature_extractor.py').is_file():
        raise StudyError(f'Không tìm thấy mã gốc tại {code_dir}.')
    # Import only functions/static methods; NEVER construct WineSearchEngine or WineDatabase.
    sys.path.insert(0, str(code_dir))
    try:
        legacy_extract = importlib.import_module('feature_extractor').extract_all_features
        legacy_engine = importlib.import_module('search_engine').WineSearchEngine
    finally:
        sys.path.pop(0)
    records = list({r['sha256']: r for r in state['gallery'] + state['queries']}.values())
    random.Random(20261129).shuffle(records)
    records = records[:samples]
    old, new, rows = [], [], []
    for record in records:
        path = Path(project) / record['path']
        image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
        reference = legacy_extract(image)
        prepared = prepare_image(path, baseline['preprocessing'], expected_sha=record['sha256'])
        mask_equal = np.array_equal(reference['prep']['mask'], prepared.mask)
        bbox_equal = tuple(reference['prep']['bbox']) == prepared.bbox
        if not mask_equal or not bbox_equal:
            raise StudyError(f'Mặt nạ/bbox khác chương trình gốc: {path}')
        vectors = {k: extract(k, baseline['features'][k], prepared) for k in FEATURES}
        errors = {k: float(np.max(np.abs(vectors[k] - reference[k]))) for k in FEATURES}
        if max(errors.values()) > 2e-6:
            raise StudyError(f'Vector khác chương trình gốc: {path}, {errors}')
        old.append(reference)
        new.append(vectors)
        rows.append({'path': record['path'], 'mask_equal': mask_equal, 'bbox_equal': bbox_equal,
                     'max_abs_vector_error': errors})
    legacy_functions = {'gch': legacy_engine.calc_histogram_intersection,
                        'rch': legacy_engine.calc_rch_similarity, 'tp': legacy_engine.calc_tp_similarity,
                        'lbp': legacy_engine.calc_lbp_similarity}
    score_errors, old_scores, new_scores = {}, {}, {}
    for kind in FEATURES:
        old_matrix = np.stack([r[kind] for r in old])
        new_matrix = np.stack([r[kind] for r in new])
        old_scores[kind] = np.stack([legacy_functions[kind](r[kind], old_matrix) for r in old])
        new_scores[kind] = np.stack([similarities(kind, baseline['features'][kind], r[kind], new_matrix) for r in new])
        score_errors[kind] = float(np.max(np.abs(old_scores[kind] - new_scores[kind])))
    fused_error = float(np.max(np.abs(fuse(old_scores, baseline['weights']) - fuse(new_scores, baseline['weights']))))
    if max([fused_error, *score_errors.values()]) > 2e-6:
        raise StudyError(f'Điểm so khớp khác chương trình gốc: {score_errors}, fusion={fused_error}')
    return {'passed': True, 'sample_count': len(records), 'tolerance': 2e-6,
            'max_abs_similarity_error': score_errors, 'max_abs_fused_error': fused_error, 'images': rows,
            'legacy_files_sha256': {name: file_sha(code_dir / name) for name in
                                   ('feature_extractor.py', 'preprocessor.py', 'search_engine.py', 'database.py')},
            'database_constructed_or_modified': False,
            'ranking_note': 'Only features/scores are compared. New ranking uses stable candidate-ID tie order and excludes self before ranking.'}

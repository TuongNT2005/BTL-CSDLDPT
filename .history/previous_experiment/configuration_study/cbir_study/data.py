from __future__ import annotations

from collections import Counter, defaultdict
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageOps

from .common import StudyError, file_sha, fingerprint, read_csv, read_json, require_columns, write_csv, write_json


def image_identity(path):
    import hashlib
    path = Path(path)
    try:
        with Image.open(path) as opened:
            image = ImageOps.exif_transpose(opened).convert("RGB")
            image.load()
            if image.size != (480, 640):
                raise StudyError(f"Ảnh phải là 480x640: {path}, hiện tại {image.size}.")
            pixel_sha = hashlib.sha256(image.tobytes()).hexdigest()
    except OSError as exc:
        raise StudyError(f"Không đọc được ảnh {path}: {exc}") from exc
    return file_sha(path), pixel_sha


def in_project(project, relative):
    path = (project / relative).resolve()
    if not path.is_relative_to(project.resolve()):
        raise StudyError(f"Đường dẫn nằm ngoài project-root: {relative}")
    return path


def scan_gallery(project, gallery_root):
    gallery_root = Path(gallery_root).resolve()
    if not gallery_root.is_relative_to(project.resolve()):
        raise StudyError("Kho ảnh cần nằm trong project-root.")
    files = [p for p in gallery_root.rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}]
    files.sort(key=lambda p: (p.parent == gallery_root, p.as_posix()))
    by_sha, by_pixel = {}, {}
    for path in files:
        digest = file_sha(path)
        if digest in by_sha:
            continue
        digest, pixel_sha = image_identity(path)
        if pixel_sha in by_pixel:
            item = by_pixel[pixel_sha]
            item["aliases_sha256"].append(digest)
        else:
            item = {"candidate_id": "G" + pixel_sha[:20], "path": path.relative_to(project).as_posix(),
                    "filename": path.name, "sha256": digest, "pixel_sha256": pixel_sha,
                    "aliases_sha256": [digest]}
            by_pixel[pixel_sha] = item
        by_sha[digest] = item
    gallery = sorted(by_pixel.values(), key=lambda item: item["candidate_id"])
    if not gallery or len({g["candidate_id"] for g in gallery}) != len(gallery):
        raise StudyError("Kho ảnh rỗng hoặc mã ảnh bị trùng.")
    for item in gallery:
        item["aliases_sha256"].sort()
    return gallery


def load_queries(project, manifest, gallery):
    rows = read_csv(manifest)
    require_columns(rows, ("query_id", "source_type", "query_path"), "Danh mục truy vấn")
    by_sha = {digest: g for g in gallery for digest in g["aliases_sha256"]}
    by_pixel = {g["pixel_sha256"]: g for g in gallery}
    result = []
    for row in rows:
        qid = row["query_id"].strip()
        source = row["source_type"].strip()
        if not qid or source not in {"internal", "external"}:
            raise StudyError(f"query_id/source_type không hợp lệ: {row}")
        path = (manifest.parent / row["query_path"]).resolve()
        if not path.is_relative_to(project.resolve()):
            raise StudyError(f"Ảnh truy vấn ngoài project-root: {path}")
        digest, pixel_sha = image_identity(path)
        if row.get("query_sha256") and digest != row["query_sha256"]:
            raise StudyError(f"Ảnh {qid} đã thay đổi so với danh mục nguồn.")
        source_sha = row.get("source_sha256", "")
        match = by_sha.get(digest) or by_pixel.get(pixel_sha) or by_sha.get(source_sha)
        if source == "internal" and match is None:
            raise StudyError(f"Không tìm được ảnh nguồn trong kho cho {qid}.")
        if source == "external" and match is not None:
            raise StudyError(f"Ảnh ngoài {qid} trùng với kho; cần thay ảnh.")
        result.append({"query_id": qid, "source_type": source, "path": path.relative_to(project).as_posix(),
                       "sha256": digest, "pixel_sha256": pixel_sha,
                       "exclude_id": match["candidate_id"] if match else "",
                       "group_id": row.get("group_id", "").strip() or pixel_sha})
    result.sort(key=lambda item: item["query_id"])
    if len({q["query_id"] for q in result}) != len(result):
        raise StudyError("query_id bị trùng.")
    return result


def make_split(queries, seed=20261129, dev_fraction=.7):
    if not 0 < dev_fraction < 1:
        raise StudyError("Tỷ lệ phát triển cần nằm giữa 0 và 1.")
    source_groups = defaultdict(lambda: defaultdict(list))
    owners = {}
    for query in queries:
        group = query["group_id"]
        source = query["source_type"]
        if group in owners and owners[group] != source:
            raise StudyError("Một group_id không được nằm trong cả hai loại nguồn ảnh.")
        owners[group] = source
        source_groups[source][group].append(query["query_id"])
    rng = random.Random(seed)
    assignments = {}
    for source in sorted(source_groups):
        groups = source_groups[source]
        keys = sorted(groups)
        if len(keys) < 2:
            raise StudyError(f"Nguồn {source} cần ít nhất hai nhóm truy vấn độc lập.")
        rng.shuffle(keys)
        target = round(sum(map(len, groups.values())) * dev_fraction)
        # Subset-sum chooses the closest achievable size without splitting a group.
        # Randomized group order makes equal-size choices reproducible from seed.
        possible = {0: ()}
        for key in keys:
            size = len(groups[key])
            for count, selected in list(possible.items()):
                possible.setdefault(count + size, selected + (key,))
        total = sum(map(len, groups.values()))
        count = min((n for n in possible if 0 < n < total), key=lambda n: (abs(n-target), n))
        chosen = set(possible[count])
        for key, ids in groups.items():
            assignments.update({qid: "dev" if key in chosen else "test" for qid in ids})
    return [{"query_id": q["query_id"], "source_type": q["source_type"], "group_id": q["group_id"],
             "split": assignments[q["query_id"]]} for q in queries]


def dataset_fingerprint(gallery, queries):
    return fingerprint({"gallery": gallery, "queries": queries})


def prepare(project, manifest, gallery_root, study_dir, seed=20261129, dev_fraction=.7):
    project, study_dir = Path(project).resolve(), Path(study_dir).resolve()
    gallery = scan_gallery(project, gallery_root)
    queries = load_queries(project, Path(manifest).resolve(), gallery)
    splits = make_split(queries, seed, dev_fraction)
    dataset_key = dataset_fingerprint(gallery, queries)
    split_key = fingerprint(splits)
    state = {"schema_version": 1, "gallery": gallery, "queries": queries, "splits": splits,
             "dataset_fingerprint": dataset_key, "split_fingerprint": split_key,
             "seed": seed, "dev_fraction": dev_fraction}
    state_path = study_dir / "data" / "study_manifest.json"
    if state_path.exists():
        old = read_json(state_path)
        if old.get("dataset_fingerprint") != dataset_key or old.get("split_fingerprint") != split_key:
            raise StudyError("Dữ liệu/cách chia đã đổi. Dùng --study-dir mới để giữ nguyên thí nghiệm trước.")
    write_json(state_path, state)
    write_csv(study_dir / "data/gallery.csv", [{k: v for k, v in g.items() if k != "aliases_sha256"} for g in gallery])
    write_csv(study_dir / "data/queries.csv", queries)
    write_csv(study_dir / "data/splits.csv", splits)
    template = study_dir / "data/qrels_template.csv"
    if not template.exists():
        rows = ({"query_id": q["query_id"], "candidate_id": g["candidate_id"], "grade": "",
                 "assessor_type": "", "note": ""}
                for q in queries for g in gallery if g["candidate_id"] != q["exclude_id"])
        write_csv(template, rows, ("query_id", "candidate_id", "grade", "assessor_type", "note"))
    return readiness(state)


def load_state(project, study_dir, verify=True):
    state = read_json(Path(study_dir) / "data/study_manifest.json")
    if state.get("dataset_fingerprint") != dataset_fingerprint(state["gallery"], state["queries"]):
        raise StudyError("Danh mục thực nghiệm đã bị sửa; cần chuẩn bị lại trong study-dir mới.")
    if state.get("split_fingerprint") != fingerprint(state["splits"]):
        raise StudyError("Cách chia dev/test đã thay đổi.")
    if verify:
        verified = {}
        for row in state["gallery"] + state["queries"]:
            path = in_project(Path(project), row["path"])
            if path not in verified:
                verified[path] = file_sha(path)
            if verified[path] != row["sha256"]:
                raise StudyError(f"Ảnh đã thay đổi: {path}. Cần chuẩn bị phiên bản dữ liệu mới.")
    return state


def select_queries(state, split):
    if split not in {"dev", "test", "all"}:
        raise StudyError("split cần là dev, test hoặc all.")
    assignments = {r["query_id"]: r["split"] for r in state["splits"]}
    return [q for q in state["queries"] if split == "all" or assignments[q["query_id"]] == split]


def eligible_matrix(gallery, queries):
    ids = [g["candidate_id"] for g in gallery]
    return np.array([[gid != q["exclude_id"] for gid in ids] for q in queries], dtype=bool)


def readiness(state):
    counts = Counter((s["split"], s["source_type"]) for s in state["splits"])
    pairs = {}
    for split in ("dev", "test", "all"):
        pairs[split] = int(eligible_matrix(state["gallery"], select_queries(state, split)).sum())
    return {"gallery_count": len(state["gallery"]), "query_count": len(state["queries"]),
            "split_counts": {f"{split}_{source}": count for (split, source), count in sorted(counts.items())},
            "required_labels": pairs, "dataset_fingerprint": state["dataset_fingerprint"],
            "relevance_status": "requires_independent_0_to_3_labels"}


def load_grades(path, state, split):
    queries = select_queries(state, split)
    selected = {q["query_id"]: i for i, q in enumerate(queries)}
    all_ids = {q["query_id"] for q in state["queries"]}
    candidates = {g["candidate_id"]: j for j, g in enumerate(state["gallery"])}
    eligible = eligible_matrix(state["gallery"], queries)
    if not Path(path).is_file():
        raise StudyError(f"Chưa có CSV điểm tham chiếu: {path}. Điền data/qrels_template.csv rồi lưu thành relevance.csv; không lấy điểm thuật toán làm đáp án.")
    rows = read_csv(Path(path))
    require_columns(rows, ("query_id", "candidate_id", "grade"), "CSV điểm tham chiếu")
    grades = np.full(eligible.shape, -1, dtype=np.int8)
    seen = set()
    for row in rows:
        qid = row["query_id"].strip()
        if qid not in all_ids:
            raise StudyError(f"query_id không có trong danh mục: {qid}")
        # Crucially, test grades (including their values) are never used by tuning.
        if qid not in selected:
            continue
        gid = row["candidate_id"].strip()
        if gid not in candidates:
            raise StudyError(f"candidate_id không có trong kho: {gid}")
        pair = qid, gid
        if pair in seen:
            raise StudyError(f"Lặp cặp điểm tham chiếu {qid}, {gid}; cần một điểm đã thống nhất.")
        seen.add(pair)
        i, j = selected[qid], candidates[gid]
        if not eligible[i, j]:
            raise StudyError(f"CSV không được chứa cặp ảnh tự khớp: {qid}, {gid}.")
        raw = (row["grade"] or "").strip()
        if not raw:
            continue
        try:
            value = float(raw)
        except ValueError as exc:
            raise StudyError(f"Điểm không hợp lệ tại {qid}, {gid}: {raw}") from exc
        if not np.isfinite(value) or value not in (0, 1, 2, 3):
            raise StudyError(f"Điểm phải là 0, 1, 2 hoặc 3 tại {qid}, {gid}.")
        grades[i, j] = int(value)
    missing = np.argwhere(eligible & (grades < 0))
    if len(missing):
        examples = [f"{queries[i]['query_id']}/{state['gallery'][j]['candidate_id']}" for i, j in missing[:3]]
        raise StudyError(f"Thiếu {len(missing)}/{int(eligible.sum())} điểm cho tập {split}. Ví dụ: {', '.join(examples)}. Ô trống không được coi là 0.")
    label_key = fingerprint([(q["query_id"], state["gallery"][j]["candidate_id"], int(grades[i, j]))
                             for i, q in enumerate(queries) for j in range(len(candidates)) if eligible[i, j]])
    return queries, grades, eligible, label_key


def reference_provenance(path, state, split):
    selected = {q['query_id'] for q in select_queries(state, split)}
    counts = Counter()
    for row in read_csv(Path(path)):
        if row['query_id'].strip() in selected and (row.get('grade') or '').strip():
            counts[(row.get('assessor_type') or 'unspecified').strip() or 'unspecified'] += 1
    ai = any(name.lower().startswith('ai') for name in counts)
    estimates = any('estimate' in name.lower() for name in counts)
    return {'assessor_type_counts': dict(sorted(counts.items())), 'contains_ai_labels': ai,
            'contains_ai_estimates': estimates,
            'interpretation': 'Provisional agreement with AI reference; not validated against human judgments.' if ai
                              else 'Reference origin recorded as supplied; independent assessment must be documented.'}

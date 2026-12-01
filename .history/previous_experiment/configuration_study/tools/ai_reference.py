"""Optional frozen DINOv2 teacher: approximate AI references, never human ground truth."""
from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import hashlib
import json
import sys
import time
import urllib.request

import numpy as np
from PIL import Image, ImageOps

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from cbir_study.common import StudyError, file_sha, fingerprint, read_csv, write_csv, write_json
from cbir_study.data import load_state

REVISION = 'c2bb04a51fab207c420665f1946016107bffc701'
MODEL_SHA = '3afdc8bc63b50558d6e5770f5b799bb82455c2311183a2de43803f343a29d917'
MODEL_URL = f'https://huggingface.co/Xenova/dinov2-small/resolve/{REVISION}/onnx/model_quantized.onnx'


def embed(project, study, work):
    import onnxruntime as ort
    state = load_state(project,study)
    work.mkdir(parents=True,exist_ok=True)
    model = work/'model.onnx'
    if not model.exists():
        print('Tải mô hình DINOv2 quantized 24 MB; ảnh được xử lý tại máy.',flush=True)
        urllib.request.urlretrieve(MODEL_URL,model)
    if file_sha(model) != MODEL_SHA:
        raise StudyError('SHA mô hình không khớp phiên bản đã cố định.')
    records = {r['sha256']:r for r in state['gallery']+state['queries']}
    hashes = sorted(records)
    options = ort.SessionOptions()
    options.intra_op_num_threads, options.inter_op_num_threads = 6,1
    session = ort.InferenceSession(str(model),sess_options=options,providers=['CPUExecutionProvider'])
    vectors = []
    started = time.perf_counter()
    for start in range(0,len(hashes),8):
        batch = []
        for digest in hashes[start:start+8]:
            path = project/records[digest]['path']
            if file_sha(path) != digest:
                raise StudyError(f'Ảnh thay đổi: {path}')
            with Image.open(path) as source:
                image = ImageOps.pad(ImageOps.exif_transpose(source).convert('RGB'),(224,224),
                                     method=Image.Resampling.BICUBIC,color='white',centering=(.5,.5))
                values = np.asarray(image,np.float32)/255
                values = (values-np.array([.485,.456,.406],np.float32))/np.array([.229,.224,.225],np.float32)
                batch.append(values.transpose(2,0,1))
        hidden = session.run(None,{session.get_inputs()[0].name:np.stack(batch)})[0]
        cls = hidden[:,0,:].astype(np.float32)
        cls /= np.linalg.norm(cls,axis=1,keepdims=True)
        vectors.extend(cls)
        print(f'{min(start+8,len(hashes))}/{len(hashes)}',flush=True)
    np.savez_compressed(work/'embeddings.npz',hashes=np.array(hashes),vectors=np.stack(vectors))
    write_json(work/'model_provenance.json',{
        'model':'Xenova/dinov2-small','revision':REVISION,'upstream':'facebook/dinov2-small',
        'model_sha256':MODEL_SHA,'model_file':'onnx/model_quantized.onnx',
        'input':'Whole RGB image letterbox 224 square, bicubic, ImageNet normalization; no center crop',
        'representation':'L2-normalized CLS token; cosine similarity',
        'runtime':'onnxruntime '+ort.__version__,'seconds':time.perf_counter()-started,
        'dataset_fingerprint':state['dataset_fingerprint']})


def fit_thresholds(scores, grades):
    """Exact minimum ordinal squared error over three increasing cut points.

    No percentiles, fixed numbers of relevant images, or CBIR feature scores.
    Each of the four score intervals must have at least one distinct calibration score.
    """
    scores, grades = np.asarray(scores,float), np.asarray(grades,int)
    if len(scores)!=len(grades) or not np.isfinite(scores).all() or not np.isin(grades,[0,1,2,3]).all():
        raise StudyError('Dữ liệu hiệu chỉnh không hợp lệ.')
    unique, inverse = np.unique(scores,return_inverse=True)
    if len(unique)<4 or set(grades.tolist()) != {0,1,2,3}:
        raise StudyError('Hiệu chỉnh cần đủ bốn mức điểm và ít nhất bốn giá trị tương đồng khác nhau.')
    cost = np.zeros((4,len(unique)))
    for grade in range(4):
        np.add.at(cost[grade],inverse,(grades-grade)**2)
    prefix = np.pad(np.cumsum(cost,axis=1),((0,0),(1,0)))
    count = len(unique)
    dp = np.full((5,count+1),np.inf)
    previous = np.full((5,count+1),-1,dtype=int)
    dp[0,0] = 0
    for levels in range(1,5):
        for stop in range(levels,count+1):
            starts = np.arange(levels-1,stop)
            proposals = dp[levels-1,starts]+prefix[levels-1,stop]-prefix[levels-1,starts]
            best = int(proposals.argmin())
            dp[levels,stop], previous[levels,stop] = proposals[best], starts[best]
    boundaries, stop = [],count
    for levels in range(4,0,-1):
        start = int(previous[levels,stop])
        if levels>1:
            boundaries.append((unique[start-1]+unique[start])/2)
        stop = start
    return np.array(boundaries[::-1])


def predict(scores, thresholds):
    return np.searchsorted(np.asarray(thresholds),np.asarray(scores),side='right').astype(np.int8)


def agreement(actual, estimated):
    actual,estimated = np.asarray(actual,int),np.asarray(estimated,int)
    confusion = np.zeros((4,4),dtype=int)
    np.add.at(confusion,(actual,estimated),1)
    return {'count':len(actual),'exact_agreement':float(np.mean(actual==estimated)),
            'within_one_grade':float(np.mean(np.abs(actual-estimated)<=1)),
            'mean_absolute_error':float(np.mean(np.abs(actual-estimated))),
            'confusion_rows_visual_columns_estimated':confusion.tolist()}


def grade_all(project,study,work,calibration):
    state = load_state(project,study)
    with np.load(work/'embeddings.npz',allow_pickle=False) as stored:
        vectors,hashes = stored['vectors'],stored['hashes'].tolist()
    provenance = json.loads((work/'model_provenance.json').read_text())
    if provenance['dataset_fingerprint'] != state['dataset_fingerprint']:
        raise StudyError('Embedding thuộc phiên bản dữ liệu khác.')
    if provenance['model_sha256'] != MODEL_SHA:
        raise StudyError('Embedding dùng mô hình khác phiên bản đã công bố.')
    if vectors.shape!=(len(hashes),384) or not np.isfinite(vectors).all():
        raise StudyError('Embedding sai kích thước hoặc có giá trị không hữu hạn.')
    np.testing.assert_allclose(np.linalg.norm(vectors,axis=1),1,atol=1e-5)
    index = {digest:i for i,digest in enumerate(hashes)}
    query_index = {q['query_id']:q for q in state['queries']}
    gallery_index = {g['candidate_id']:g for g in state['gallery']}
    dev = {s['query_id'] for s in state['splits'] if s['split']=='dev'}
    splits = {s['query_id']:s['split'] for s in state['splits']}
    reviewed = read_csv(calibration)
    seen = set()
    for row in reviewed:
        pair = row['query_id'],row['candidate_id']
        if pair in seen or pair[0] not in dev or pair[1] not in gallery_index:
            raise StudyError('Cặp hiệu chỉnh lặp/không hợp lệ hoặc thuộc test.')
        seen.add(pair)
        query,candidate = query_index[pair[0]],gallery_index[pair[1]]
        if query['exclude_id']==pair[1]:
            raise StudyError('Hiệu chỉnh chứa ảnh tự khớp.')
        row['teacher_cosine'] = float(vectors[index[query['sha256']]] @ vectors[index[candidate['sha256']]])
        row['grade'] = int(row['grade'])
        if row['grade'] not in (0,1,2,3) or row['assessor_type']!='ai_visual_review':
            raise StudyError('Cần điểm AI đã xem trực tiếp cho tập hiệu chỉnh.')
    x = np.array([r['teacher_cosine'] for r in reviewed])
    y = np.array([r['grade'] for r in reviewed])
    thresholds = fit_thresholds(x,y)
    # Leave one QUERY out. This diagnostic does not claim a human validation set.
    cv = np.zeros(len(reviewed),dtype=np.int8)
    groups = np.array([r['query_id'] for r in reviewed])
    for qid in sorted(set(groups)):
        held = groups==qid
        fold_thresholds = fit_thresholds(x[~held],y[~held])
        cv[held] = predict(x[held],fold_thresholds)
    manual = {(r['query_id'],r['candidate_id']):r['grade'] for r in reviewed}
    gallery_vectors = vectors[[index[g['sha256']] for g in state['gallery']]]
    rows = []
    for query in state['queries']:
        scores = gallery_vectors @ vectors[index[query['sha256']]]
        estimated = predict(scores,thresholds)
        for j,candidate in enumerate(state['gallery']):
            pair = query['query_id'],candidate['candidate_id']
            if candidate['candidate_id']==query['exclude_id']:
                continue
            direct = pair in manual
            rows.append({'query_id':pair[0],'candidate_id':pair[1],
                         'query_filename':Path(query['path']).name, 'candidate_filename':candidate['filename'],
                         'split':splits[pair[0]], 'source_type':query['source_type'],
                         'grade':manual[pair] if direct else int(estimated[j]),
                         'assessor_type':'ai_visual_review' if direct else 'ai_model_estimate',
                         'review_status':'visually_reviewed_by_assistant' if direct else 'estimated_not_pairwise_reviewed',
                         'teacher_cosine':f'{float(scores[j]):.8f}',
                         'note':'Single AI assessor; provisional reference, not human ground truth.'})
    write_csv(study/'data/relevance.csv',rows)
    folder = study/'data/ai_grading'
    for row, estimate in zip(reviewed,cv):
        row['out_of_query_estimate'] = int(estimate)
    write_csv(folder/'calibration.csv',reviewed)
    report = {
        'reference_kind':'ai_estimated_provisional','is_human_ground_truth':False,
        'single_ai_assessor':True,'pair_count':len(rows),'direct_visual_pair_count':len(manual),
        'estimated_pair_count':len(rows)-len(manual),'grade_distribution':dict(Counter(r['grade'] for r in rows)),
        'thresholds':thresholds.tolist(),'threshold_fit':'Minimum ordinal squared error on dev AI visual reviews',
        'thresholds_calibrated_on':'dev_only','test_grades_used_for_calibration':False,
        'calibration_query_ids':sorted(set(groups)),'in_sample_agreement':agreement(y,predict(x,thresholds)),
        'leave_one_query_out_agreement':agreement(y,cv),'model':provenance,
        'rubric':{'0':'Very little overall resemblance','1':'Some resemblance; low overall similarity',
                  '2':'Clearly similar overall; relevant','3':'Very similar overall'},
        'limitations':['Only calibration pairs were directly examined; all other pair grades are model estimates.',
                       'Teacher is separate from GCH/RCH/TP/LBP, but can have correlated errors and visual biases.',
                       'No independent human assessor or human validation has been performed.',
                       'Tuning and test results measure agreement with this AI reference, not proven user satisfaction.'],
        'calibration_fingerprint':fingerprint([(r['query_id'],r['candidate_id'],r['grade']) for r in reviewed]),
        'relevance_csv_sha256':file_sha(study/'data/relevance.csv')}
    write_json(folder/'grading_report.json',report)
    write_json(folder/'model_provenance.json',provenance)
    print(json.dumps({k:v for k,v in report.items() if k not in ('model','rubric','limitations')},ensure_ascii=False,indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['embed','grade'])
    parser.add_argument('--project-root',type=Path,default=Path(__file__).resolve().parents[2])
    parser.add_argument('--work-dir',type=Path)
    parser.add_argument('--calibration',type=Path)
    args = parser.parse_args()
    project = args.project_root.resolve()
    study = project/'configuration_study'
    work = args.work_dir or study/'cache/ai_teacher'
    try:
        if args.stage=='embed':
            embed(project,study,work)
        else:
            grade_all(project,study,work,args.calibration or study/'data/ai_grading/calibration.csv')
    except (StudyError,OSError,KeyError) as exc:
        print(f'LỖI: {exc}',file=sys.stderr)
        return 2
    return 0


if __name__=='__main__':
    for stream in (sys.stdout,sys.stderr):
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8')
    raise SystemExit(main())

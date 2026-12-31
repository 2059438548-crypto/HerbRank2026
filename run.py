"""读取课程原始 ZIP 或解压目录，生成提交文件，可选运行验证。"""
import os
for key in ('OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'OMP_NUM_THREADS',
            'BLIS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
    os.environ[key] = '1'

import argparse
import csv
import hashlib
import io
import json
import math
import zipfile
from pathlib import Path

import numpy as np
from recommender import Recommender

ROOT = Path(__file__).resolve().parent
DATASET = 'Herb_Recommendation_2026'


def locate(source):
    if source:
        return source
    for parent in (ROOT, Path.cwd(), ROOT.parent):
        for candidate in (parent/(DATASET+'.zip'), parent/DATASET, parent):
            if candidate.is_file() or (candidate/'data/test.csv').is_file():
                return candidate
    raise FileNotFoundError('请把原始课程压缩包放在脚本旁边，或指定 --source 路径')


def read_dataset(source):
    wanted = ['data/'+name+'.csv' for name in
              ('items', 'symptoms', 'user_features', 'test', 'train_interactions')]
    wanted.append('features/symptom_bge.npz')
    if source.is_file():
        with zipfile.ZipFile(source) as z:
            files = {name: z.read(DATASET+'/'+name) for name in wanted}
    else:
        files = {name: (source/name).read_bytes() for name in wanted}

    def rows(name, headers):
        raw = io.StringIO(files['data/'+name+'.csv'].decode('utf-8-sig'))
        reader = csv.reader(raw, strict=True)
        if next(reader) != headers.split():
            raise ValueError('表头不匹配 '+name)
        return reader

    def vocabulary(name, headers):
        by_id = {int(i): v for i, v in rows(name, headers)}
        return [by_id[i] for i in range(len(by_id))]

    symptoms = vocabulary('symptoms', 'symptom_id symptom_name')
    herbs = vocabulary('items', 'item_id herb_name')
    with np.load(io.BytesIO(files['features/symptom_bge.npz']), allow_pickle=False) as pack:
        if (pack['symptom_names'].tolist() != symptoms or
                pack['symptom_ids'].tolist() != list(range(len(symptoms)))):
            raise ValueError('BGE 词表不匹配')
        emb = pack['vectors'].astype(float)

    def parse(value):
        seq = json.loads(value)
        if (not isinstance(seq, list) or not seq or len(seq) != len(set(seq)) or
                any(type(i) is not int or not 0 <= i < len(symptoms) for i in seq)):
            raise ValueError('症状数组无效')
        return tuple(sorted(seq))

    features = []
    for uid, values in rows('user_features', 'user_id symptom_ids'):
        if int(uid) != len(features):
            raise ValueError('需要课程数据原始的连续 user_id 顺序')
        features.append(parse(values))
    test = []
    for uid, values in rows('test', 'user_id symptom_ids'):
        uid = int(uid)
        if not 0 <= uid < len(features) or features[uid] != parse(values):
            raise ValueError('测试症状不匹配')
        test.append(uid)
    if len(set(test)) != len(test):
        raise ValueError('测试编号重复')
    labels = [set() for _ in features]
    for uid, item in rows('train_interactions', 'user_id item_id'):
        uid, item = int(uid), int(item)
        if not (0 <= uid < len(features) and 0 <= item < len(herbs)) or item in labels[uid]:
            raise ValueError('训练交互无效')
        labels[uid].add(item)
    train = np.array([i for i, s in enumerate(labels) if s])
    if set(test) != set(range(len(features)))-set(train):
        raise ValueError('训练和测试未正确划分')
    labels = [tuple(sorted(s)) for s in labels]
    data = Recommender(features, labels, symptoms, herbs, emb)
    digests = {key: hashlib.sha256(val).hexdigest() for key, val in files.items()}
    return data, train, np.array(test), digests


def save_checked(path, test, preds, count):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['user_id', 'item_ids'])
        for uid, row in zip(test, preds, strict=True):
            writer.writerow([int(uid), json.dumps(row.tolist(), separators=(',', ':'))])
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f, strict=True)
        if next(reader) != ['user_id', 'item_ids']:
            raise ValueError('输出表头错误')
        for (uid, field), target, expected in zip(reader, test, preds, strict=True):
            ids = json.loads(field)
            if (int(uid) != target or ids != expected.tolist() or len(ids) != 5 or
                    len(set(ids)) != 5 or any(type(j) is not int or not 0 <= j < count for j in ids)):
                raise ValueError(f'无效输出行 {uid}')
    return hashlib.sha256(path.read_bytes()).hexdigest()


def evaluate(model, ids, predictions):
    truth = model.y[ids]
    selected = truth[np.arange(len(ids))[:, None], predictions].toarray()
    return selected.sum(1)*2/(5+model.lengths[ids])


def splits(model, train, test):
    pos = np.arange(len(train))
    blocks = pos*5//len(train)
    random = np.random.default_rng(2026).permutation(len(train)) % 5
    for mode, tags in [('block', blocks), ('random', random)]:
        for j in range(5):
            yield mode, j+1, train[tags != j], train[tags == j]
    for j in range(1, 5):
        yield 'forward', j+1, train[blocks < j], train[blocks == j]
    # 刻意让测试集中相对高频的症状更集中，属于压力测试。
    a = model.x[train]
    ratio = (model.x[test].sum(0).A1+4)/(a.sum(0).A1+16)
    score = (a @ np.log(ratio*len(train)/len(test)))/model.sizes[train]**.3
    order = np.argsort(-score + np.random.default_rng(142).normal(size=len(train))*.18)
    n_val = math.ceil(len(train)/5)
    yield 'shift', 1, np.sort(train[order[n_val:]]), np.sort(train[order[:n_val]])


def validate(model, train, test, out):
    records = []
    totals = {}
    for mode, fold, fit, val in splits(model, train, test):
        all_preds, interval = model.predict(fit, val, compare=True)
        seen = np.isin(model.group[val], np.unique(model.group[fit]))
        # 标签只在预测完成后参与打分和重复率诊断。
        fitted = {model.keys[i] for i in fit}
        identical = sum(model.keys[i] in fitted for i in val)
        for name, preds in all_preds.items():
            scores = evaluate(model, val, preds)
            totals.setdefault((mode, name), []).append(scores)
            records.append([mode, fold, name, len(fit), len(val), scores.mean(),
                            int((~seen).sum()), scores[~seen].mean(), identical, json.dumps(interval)])
        print(mode, fold, 'F1@5', round(records[-len(all_preds)][5], 6), flush=True)
    with (out/'validation.csv').open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f)
        writer.writerow('split fold model fit_size val_size F1_at_5 unseen_size unseen_F1 exact_duplicates order_band'.split())
        writer.writerows(records)
    summary = {}
    for (mode, name), vectors in totals.items():
        values = np.concatenate(vectors)
        summary.setdefault(mode, {})[name] = math.fsum(values)/len(values)
    (out/'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(json.dumps(summary, indent=2))


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, help='原始比赛 ZIP 或含 data 和 features 的目录')
    parser.add_argument('--out', type=Path, default=ROOT/'output', help='空的结果目录')
    parser.add_argument('--validate', action='store_true', help='同时计算本地验证指标')
    args = parser.parse_args()
    if args.out.exists() and any(args.out.iterdir()):
        parser.error('目录非空。请用 --out 指定另一目录以保留旧结果。')
    model, tr, te, checksums = read_dataset(locate(args.source))
    args.out.mkdir(parents=True, exist_ok=True)
    all_preds, band = model.predict(tr, te)
    result = {'inputs': checksums, 'training_rows': len(tr), 'test_rows': len(te),
              'order_band': band, 'predictions': {}}
    for name, preds in all_preds.items():
        file = args.out/(name+'.csv')
        sha = save_checked(file, te, preds, len(model.herbs))
        result['predictions'][file.name] = sha
        print(file.name, len(te), 'rows OK', sha, flush=True)
    (args.out/'manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    if args.validate:
        validate(model, tr, te, args.out)


if __name__ == '__main__':
    run()

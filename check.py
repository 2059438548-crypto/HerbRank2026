"""独立检查结果文件、跨次复现和评分公式。无需 PyTorch。"""
from run import ROOT, locate, read_dataset, splits, evaluate
import argparse
import csv
import hashlib
import json
import math

import numpy as np
from pathlib import Path


def f1_at_5(predictions, truth):
    if set(predictions) != set(truth):
        raise ValueError('验证集覆盖不全')
    return math.fsum(2*len(set(predictions[i]) & terms)/(5+len(terms))
                     for i, terms in truth.items())/len(truth)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--out', type=Path, default=ROOT/'output')
    args = parser.parse_args()
    model, train, test, digests = read_dataset(locate(args.source))
    manifest = json.loads((ROOT/'reference/manifest.json').read_text(encoding='utf-8'))
    if digests != manifest['inputs']:
        raise ValueError('输入数据与实验版本不同，请使用课程原始数据')
    for filename, expected in manifest['predictions'].items():
        path = args.out/filename
        mapping = {}
        with path.open(encoding='utf-8-sig', newline='') as stream:
            reader = csv.DictReader(stream, strict=True)
            if reader.fieldnames != ['user_id', 'item_ids']:
                raise ValueError('列名错误')
            for row in reader:
                i = int(row['user_id'])
                rank = json.loads(row['item_ids'])
                if (None in row or i in mapping or type(rank) is not list or len(rank)!=5
                        or len(set(rank))!=5 or
                        any(type(j) is not int or j not in range(model.y.shape[1]) for j in rank)):
                    raise ValueError('格式有误或重复编号')
                mapping[i] = rank
        if list(mapping) != test.tolist():
            raise ValueError('覆盖或顺序不符')
        same = hashlib.sha256(path.read_bytes()).hexdigest() == expected
        print(filename, '有效行', len(mapping), '与参考文件逐字节一致', same)
        if not same:
            raise ValueError('文件内容不同，请核对版本、环境及运行参数')
    _, _, fit, val = next(splits(model, train, test))
    group_truth = {i: set(model.y.getrow(i).indices) for i in val}
    predictions, _ = model.predict(fit, val, compare=True)
    for name, matrix in predictions.items():
        direct = f1_at_5(dict(zip(val, matrix)), group_truth)
        vectorized = evaluate(model, val, matrix).mean()
        if abs(direct - vectorized) > 1e-12:
            raise ArithmeticError('两种计分方式不一致')
        print('连续分块第 1 折', name, round(direct, 8))


if __name__ == '__main__':
    main()

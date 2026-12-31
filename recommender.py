"""课程 Top-5 模型。只用训练集的用药标签。模型分数仅供离线排序。"""
from collections import Counter
from pathlib import Path

import numpy as np
from scipy import sparse as sp
from scipy.ndimage import uniform_filter1d
from scipy.special import expit


# 简体字的近似笔画分组，用于识别词表名字与资料编排的关系。
# 未覆盖的首字不加分。没有为特定 user_id 设置规则。
STROKES = {
    2: '丁人儿', 3: '三大川干山小马土广', 4: '木升牛天巴乌车丹水',
    5: '甘白半生石五玄龙瓜艾代母冬玉', 6: '当防朱肉地芍全红冰竹百血芜安阳自刘',
    7: '附陈杏麦羌牡皂赤苍连沉远吴杜没阿诃沙芦何补芫苏谷决豆花鸡',
    8: '细知青泽乳茴炙郁苦金使延枇芡狗侧昆法松虎降夜贯',
    9: '茯枳厚香栀荆前砂独神草柏牵胡钩茵枸威珍穿姜禹炮荜莱骨胆莲虻韭茜',
    10: '柴桔桑桃秦莪桂党高射益荷通夏海铅浮鬼',
    11: '黄麻羚菊菟续猪鹿酸旋蛇淡萝绿常梨商葫葶',
    12: '雄犀滑葛紫琥款寒硼斑罂硫葱', 13: '蒲蜈蒺煎雷槐蓖蜂零',
    14: '槟蝉磁熊漏蔓', 15: '僵熟樟蕤', 16: '薄橘薏', 17: '藁檀藜薤',
    18: '瞿覆藕', 19: '藿鳖蟾', 21: '麝',
}


def indicator(sets, width):
    lengths = [len(s) for s in sets]
    indices = np.array([i for s in sets for i in s], dtype=int)
    return sp.csr_matrix((np.ones(len(indices)), indices, np.r_[0, np.cumsum(lengths)]),
                         shape=(len(sets), width))


def themes(symptoms, herbs):
    """固定的语言模型语义特征，无联网推理。每一行是一个软主题。"""
    xs, ys = [], []
    path = Path(__file__).with_name('themes.txt')
    for line in path.read_text(encoding='utf-8').splitlines():
        if not line.strip() or line.startswith('#'):
            continue
        a, b = line.split('|')
        for side, vocab, rows, weights in (
            (a, symptoms, xs, (1., .55, .26)), (b, herbs, ys, (1., .60, .30))
        ):
            vec = np.zeros(len(vocab))
            for tokens, val in zip(side.split('/'), weights, strict=True):
                for token in tokens.split():
                    vec[vocab.index(token)] = val
            rows.append(vec)
    x, y = np.stack(xs), np.stack(ys)
    return x / (.2 + (x*x).sum(0))**.22, 2.85*y/y.sum(1, keepdims=True)


def local_effects(b, fit, predict, names):
    """在训练序列中识别过度集中的标签。仅对整段留出启用首字外推。"""
    rate = b.mean(0).A1
    peak = np.zeros(b.shape[1])
    loc = np.zeros(len(peak), dtype=int)
    parts = []
    row_max = np.zeros(len(fit))
    # 按列分批，避免创建多份 27012 x 805 的浮点数组。
    for first in range(0, b.shape[1], 64):
        sl = slice(first, first+64)
        y = b[:, sl].toarray().astype('f')
        mu = rate[sl].astype('f')
        mx = np.zeros_like(y)
        for width in (17, 51, 121):
            freq = uniform_filter1d(y, width, axis=0, mode='reflect')
            np.maximum(mx, (freq-mu-.5/np.sqrt(width))/(1-mu), out=mx)
        row_max = np.maximum(row_max, mx.max(1))
        parts.append(sp.csr_matrix(y * (mx > .39) * mx**2))
        wave = (uniform_filter1d(y, 41, axis=0, mode='constant') - mu)/(1-mu)
        peak[sl], loc[sl] = wave.max(0), fit[wave.argmax(0)]
    adjust = sp.diags(1/(.001+np.maximum(.43, row_max))**2) @ sp.hstack(parts)
    zero = np.zeros(len(names))
    if predict.max() - predict.min() + 1 != len(predict):
        return adjust, zero, None
    char_count = {ch: count for count, chars in STROKES.items() for ch in chars}
    strokes = np.array([char_count.get(name[0], 0) for name in names])
    strong = (peak > .68) & (strokes > 0)
    order = np.argsort(loc, kind='stable')
    left = order[(strong & (loc < predict.min()))[order]][-5:]
    right = order[(strong & (loc > predict.max()))[order]][:5]
    if len(left) + len(right) < 4:
        return adjust, zero, None
    lo = np.median(strokes[left]) if len(left) else 0
    hi = np.median(strokes[right]) if len(right) else 25
    if hi <= lo:
        return adjust, zero, None
    active = ((strokes > lo) & (strokes < hi)).astype(float)
    active[strokes == hi] = .35
    return adjust, active, [float(lo), float(hi)]


class Recommender:
    def __init__(self, features, labels, symptoms, herbs, embedding):
        self.x = indicator(features, len(symptoms))
        self.y = indicator(labels, len(herbs))
        self.sizes = np.array(list(map(len, features)))
        self.lengths = np.array(list(map(len, labels)))
        self.herbs = herbs
        self.terms, self.targets = themes(symptoms, herbs)
        self.sim = embedding @ embedding.T
        np.fill_diagonal(self.sim, 0)
        self.group = np.unique([' '.join(map(str, row)) for row in features],
                               return_inverse=True)[1]
        self.groups = indicator([[i] for i in self.group], self.group.max()+1)
        self.keys = list(zip(features, labels))

    def borrow(self, a, b, c, w, h, f, base):
        """BGE 近邻、无标签症状图、药物残差共现和岭回归。"""
        smooth = (f + 15*base)/(h + 15)
        knn = np.exp((self.sim-1)/.063) * (h.T/(h.T+30))**1.25
        sem = knn @ smooth / (knn.sum(1, keepdims=True)+1e-15)

        # 共现图可以利用本轮待预测的症状，不能使用这些行的处方。
        co = (a.T@a + c.T@c).toarray()
        np.fill_diagonal(co, 0)
        sim = (co/(co.sum(1, keepdims=True)+5))**.9 * (h.T/(h.T+30))**1.1
        rel = (sim @ smooth + .08*base)/(sim.sum(1, keepdims=True)+.08)

        gram = (b.T @ sp.diags(w) @ b).toarray()/w.sum()
        diag = gram.diagonal().copy()
        cov = gram - np.outer(diag, diag)
        precision = np.linalg.inv(cov + np.diag(.5*diag+.001))
        graph = np.eye(len(diag)) - precision/precision.diagonal()
        residual = f-h*base
        hh = np.maximum(.08*base, base+(residual/(h+6)) @ graph)
        sm = (f + 18*(.33*sem+.27*rel+.40*hh))/(h+18)
        sm = np.maximum(.04*base, sm+.11*(hh-base))

        corr = (a.T @ sp.diags(w) @ a).toarray()
        penalty = .45*np.diag(h[:, 0]) + .55*corr + np.eye(len(h))*12
        return sm, np.linalg.solve(penalty, residual)

    def adapt(self, a, b, c, query, size):
        """估计症状频率漂移、药品层面的修正量，以及每行的主题分数。"""
        n = a.shape[0]
        old, new = a.sum(0).A1, c.sum(0).A1*n/c.shape[0]
        log_ratio = np.log((new+10)/(old+10))
        change = (query @ log_ratio)[:, None] / size**.55
        count = b.sum(0).A1
        cross = (b.T @ a).toarray() - np.outer(count, old)/n
        cross /= np.sqrt(count[:, None]+120)*np.sqrt(old[None, :]+35)
        delta = np.clip((new-old)/np.sqrt(old+35), -5, 5)
        shift1 = (cross @ delta)/np.sqrt(count/120+1)
        drift = (a @ np.log((new+12)/(old+12))) / a.sum(1).A1**.6
        shift2 = ((drift-drift.mean()) @ b)/(count+120)
        scale = np.exp(np.clip(.08*shift1+.72*shift2, -.30, .30))
        hits = query @ self.terms.T
        weights = (hits/(1+.10*(self.terms>0).sum(1)))**3.8
        thematic = weights @ self.targets / (weights.sum(1, keepdims=True)+1e-12)
        confidence = np.minimum(1, hits.max(1, keepdims=True)/(.57*np.sqrt(size)))
        return scale, expit(4*(change-.95)), thematic, confidence

    def predict(self, fit, ids, compare=False):
        if np.intersect1d(fit, ids).size or np.any(self.lengths[fit] == 0):
            raise ValueError('划分有误，训练标签缺失或与待预测行重叠')
        fit = np.sort(fit)
        a, b, c = self.x[fit], self.y[fit], self.x[ids]
        # 对相同症状只算一次，输出时还原为原始测试次序。
        _, pos, back = np.unique(self.group[ids], return_index=True, return_inverse=True)
        u = ids[pos]
        query = self.x[u]
        size = self.sizes[u, None]
        groups = self.groups[fit]
        target_groups = self.groups[u]
        repeated = Counter(self.keys[i] for i in fit)
        dup = np.array([1/repeated[self.keys[i]] for i in fit])
        w0 = 11/(self.lengths[fit]+5.)
        w = w0 * dup**.72
        excess, mark, interval = local_effects(b, fit, ids, self.herbs)
        adj = b - .68*excess
        base = (w @ adj) / w.sum()

        def stats(design, target, weights):
            m = design.T @ sp.diags(weights)
            return (m @ target).toarray(), m.sum(1).A

        f, h = stats(a, adj, w)
        counts, totals = stats(groups, adj, w)
        g, k = target_groups @ counts, target_groups @ totals
        sm, beta = self.borrow(a, b, c, w, h, f, base)
        log_score = (query @ np.log(sm+1e-9))/size - .62*(1-1/size)*np.log(base+1e-9)
        pooled = np.exp(log_score*size**.65)
        pooled *= (query @ sm).sum(1, keepdims=True)/size/pooled.sum(1, keepdims=True)
        linear = np.maximum(0, base+(query @ beta)/size**.45)
        prior = .8*pooled+.2*linear
        # 更长的症状组合本身更有区分度，少量精确匹配也能参与排序。
        reg = np.select([size==1, size==2, size==3], [130., 23., 3.], default=1.1)
        stable = (g + prior*reg)/(k+reg)
        scale, drift, semantic, conf = self.adapt(a, b, c, query, size)
        support = (query @ h)/size
        tail = mark * np.clip(.08/(base+.005), .5, 2)**.28

        def blend(boost, const, sparse, moved):
            mix = conf * (const + sparse/(1+support/60) + moved*drift)
            return stable*(1+boost*tail)*scale*(1-mix) + semantic*mix

        result = {'submission': blend(.22, .03, .22, .18),
                  'stable': stable,
                  'transfer': blend(.35, .09, .18, .63)}
        if compare:
            # 参照模型按完整症状组统计，遇到没有匹配的组合才主要依赖单症状。
            f0, h0 = stats(a, b, w0)
            fg, hg = stats(groups, b, w0)
            marginal = (query @ ((f0 + 10*(w0 @ b/w0.sum()))/(h0+10)))/size
            result['lookup'] = (target_groups @ fg + .1*marginal)/(target_groups @ hg + .1)
            result['marginal'] = marginal
        output = {}
        for name, scores in result.items():
            if not np.isfinite(scores).all():
                raise ArithmeticError(f'{name} 的预测含非有限值')
            order = np.argsort(-scores, axis=1, kind='stable')[:, :5]
            output[name] = order[back]
        return output, interval

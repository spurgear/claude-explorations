"""Compare memorisation-phase test-label ranks with the 'row/column count' prediction, and per-pair rank with time-to-learn."""
import sys, glob, numpy as np
def spearman(x, y):
    rx = np.argsort(np.argsort(x)); ry = np.argsort(np.argsort(y)); return np.corrcoef(rx, ry)[0, 1]
def count_pred(d):
    te, yte, rs, cs, P = d['te'], d['yte'], d['rowseen'], d['colseen'], int(d['P'])
    S = rs[te[:, 0]].astype(int) + cs[te[:, 1]].astype(int)          # score per label
    sy = S[np.arange(len(yte)), yte]
    pr = (S > sy[:, None]).sum(1) + 0.5 * ((S == sy[:, None]).sum(1) - 1)
    return pr, sy, S
mode = sys.argv[1]
if mode == 'nowd':
    print('frac seed | true-label score always 0 | step-of-first-100%-train | mean rank at that step / at end | count-model mean rank | formula (P-1)(1-(1-f)^2/2) | per-pair spearman(actual, count model) at end | logit gap: labels seen in row+col vs neither')
    for fn in sorted(glob.glob('nowd_*.npz')):
        d = np.load(fn); P = int(d['P']); f = float(fn.split('_')[1])
        pr, sy, S = count_pred(d)
        i_mem = int(np.argmax(d['tracc'] >= 1.0)); rk = d['rank']
        zt = d['zt_final']; 
        zc = zt - zt.mean(1, keepdims=True)
        gap2 = zc[S == 2].mean() - zc[S == 0].mean(); gap1 = zc[S == 1].mean() - zc[S == 0].mean()
        print(fn, (sy == 0).all(), d['steps'][i_mem], '%.1f / %.1f' % (rk[i_mem].mean(), rk[-1].mean()), '%.1f' % pr.mean(),
              '%.1f' % ((P - 1) * (1 - (1 - f) ** 2 / 2)), '%.2f' % spearman(rk[-1], pr), 'S=1: %.2f S=2: %.2f' % (gap1, gap2),
              'test acc end %.3f' % d['acc'][-1])
else:
    print('run | grok step (test>=0.9) | spearman(rank at memorisation, step learned) | same, count-model rank | mean learn step: pairs ranked bottom-third vs top-third at memorisation')
    for fn in sorted(glob.glob('wd_*.npz')):
        d = np.load(fn); st = d['steps']; C = d['correct']; rk = d['rank']
        g = np.argmax(d['acc'] >= 0.9); gs = st[g] if d['acc'][g] >= 0.9 else None
        # learned step: first eval after which the pair stays correct to the end
        last_wrong = np.array([np.max(np.where(~C[:, j])[0]) if (~C[:, j]).any() else -1 for j in range(C.shape[1])])
        learned = np.where(last_wrong + 1 < len(st), st[np.minimum(last_wrong + 1, len(st) - 1)], np.inf)
        i_mem = int(np.argmax(d['tracc'] >= 1.0)); r0 = rk[i_mem]
        ok = np.isfinite(learned)
        pr, _, _ = count_pred(d)
        lo, hi = np.quantile(r0, [1/3, 2/3])
        print(fn, gs, 'mem@%d' % st[i_mem], '%.2f' % spearman(r0[ok], learned[ok]), '%.2f' % spearman(pr[ok], learned[ok]),
              'bottom %.0f vs top %.0f' % (learned[ok & (r0 >= hi)].mean(), learned[ok & (r0 <= lo)].mean()), 'unlearned %d' % (~ok).sum(),
              'final acc %.3f' % d['acc'][-1])
if mode in ('within', 'within_wd'):
    # Inside the group of labels the count model can't tell apart (score 0: never a target in row a or column b),
    # where does the true label sit? 0.5 = chance, 1.0 = top of the group. Needs logits over time, so re-derive from rank:
    # rank among all = (#labels with S>0 above it) + rank inside S=0 group. We only saved overall rank, so use final logits
    # for 'within', and for the time course compute it from saved per-step 'within' if present.
    for fn in sorted(glob.glob(('nowd_' if mode == 'within' else 'wd_') + '*.npz')):
        d = np.load(fn); pr, sy, S = count_pred(d)
        if 'within' in d.files:
            w = d['within']; st = d['steps']; i_mem = int(np.argmax(d['tracc'] >= 1.0))
            g = np.argmax(d['acc'] >= 0.9)
            pts = [i_mem] + [i for i in range(len(st)) if st[i] in (250, 500, 1000, 1500, 2000, 3000, 4000, 6000)]
            print(fn, 'grok@%s' % (st[g] if d['acc'][g] >= .9 else None),
                  ' '.join('%d:%.2f/acc%.2f' % (st[i], w[i], d['acc'][i]) for i in pts))
        else:
            zt = d['zt_final']; zy = zt[np.arange(len(sy)), d['yte']]
            Z0 = (S == 0); n0 = Z0.sum(1) - 1
            above = ((zt > zy[:, None]) & Z0).sum(1)
            print(fn, 'within-group percentile of true label (final): %.3f' % np.mean(1 - above / np.maximum(n0, 1)))

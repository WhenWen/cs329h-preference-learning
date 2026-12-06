"""j0243 (literature proposer): cycles in dense per-prompt human pairwise data (Rapidata text-to-image).

Data (ungated, CDLA-permissive): Rapidata/human-{style,coherence,alignment}-preferences-images.
282 prompts x 6 models x ~4 images; ~63.7k cross-model image pairs per criterion, ~17-26 crowd votes per pair,
voter country/language in detailed_results. We read only the non-image parquet columns (range reads).

Per prompt and criterion:
  model level (n=6, votes summed over image pairs) and image level (n~24, incomplete graph, no same-model edges):
  strict / weak Condorcet winner, strict majority cycle, cyclic triads, logit-scale weighted Hodge cyclic share kappa,
  Borda winner vs maximal-lottery support; each compared with a parametric BT null (fitted BT, same vote counts).
Pooling tests: criteria pooled (votes summed) vs within criterion; language groups vs pooled (style only).
Usage: python sim/j0243_rapidata.py [max_files_per_criterion] [n_boot]
"""
import json, os, sys, time, traceback
from collections import defaultdict
import numpy as np

OUT = os.environ.get("LOOP_RUN_DIR", "out_j0243")
os.makedirs(OUT, exist_ok=True)
MAXF = int(sys.argv[1]) if len(sys.argv) > 1 else 10 ** 6
NB = int(sys.argv[2]) if len(sys.argv) > 2 else 200
CRITS = ["style", "coherence", "alignment"]
LOG = open(os.path.join(OUT, "log.txt"), "a")


def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True)
    LOG.write(s + "\n"); LOG.flush()


def load(crit):
    import pyarrow.parquet as pq
    from huggingface_hub import HfFileSystem
    fs = HfFileSystem()
    files = sorted(fs.glob(f"datasets/Rapidata/human-{crit}-preferences-images/data/*.parquet"))[:MAXF]
    cols = ["prompt", "votes_image1", "votes_image2", "model1", "model2", "image1_path", "image2_path"]
    cols.append("detailed_results")
    def one(f):
        for attempt in range(4):
            try:
                t0 = time.time()
                with fs.open(f, "rb", block_size=256 * 1024, cache_type="bytes") as fh:
                    t = pq.ParquetFile(fh).read(columns=cols)
                log("read", f.split("/")[-1], t.num_rows, "rows", round(time.time() - t0, 1), "s")
                return t.to_pylist()
            except Exception as e:
                log("retry", f, repr(e)[:200]); time.sleep(5 * (attempt + 1))
        return []
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(12) as ex:
        parts = list(ex.map(one, files))
    rows = [r for part in parts for r in part]
    log(crit, "files", len(files), "rows", len(rows))
    return rows


# ---------------- statistics ----------------
def bt_fit(W, ridge=1e-2, iters=100):
    """W[i,j] = wins of i over j. Returns centred strengths (MLE with small ridge for separation)."""
    n = W.shape[0]
    N = W + W.T
    s = np.zeros(n)
    for _ in range(iters):
        D = s[:, None] - s[None, :]
        S = 1 / (1 + np.exp(-D))
        g = (W - N * S).sum(1) - ridge * s
        Hm = N * S * (1 - S)
        H = np.diag(Hm.sum(1)) - Hm + ridge * np.eye(n)
        step = np.linalg.lstsq(H, g, rcond=None)[0]
        s = s + step
        s -= s.mean()
        if np.abs(step).max() < 1e-9:
            break
    return s


def kappa(W):
    """Weighted logit-scale Hodge cyclic share on the observed graph."""
    N = W + W.T
    iu = np.triu_indices(W.shape[0], 1)
    m = N[iu] > 0
    if m.sum() == 0:
        return np.nan
    i, j = iu[0][m], iu[1][m]
    w = N[i, j]
    Y = np.log((W[i, j] + 0.5) / (W[j, i] + 0.5))
    n = W.shape[0]
    B = np.zeros((len(i), n)); B[np.arange(len(i)), i] = 1; B[np.arange(len(i)), j] = -1
    sw = np.sqrt(w)
    s = np.linalg.lstsq(B * sw[:, None], Y * sw, rcond=None)[0]
    r = Y - B @ s
    den = (w * Y ** 2).sum()
    return float((w * r ** 2).sum() / den) if den > 0 else np.nan


SPLIT_RNG = np.random.default_rng(12345)


def curl_resid(W, w, i, j, n):
    Y = np.log((W[i, j] + 0.5) / (W[j, i] + 0.5))
    B = np.zeros((len(i), n)); B[np.arange(len(i)), i] = 1; B[np.arange(len(i)), j] = -1
    sw = np.sqrt(w)
    s_ = np.linalg.lstsq(B * sw[:, None], Y * sw, rcond=None)[0]
    return Y, Y - B @ s_


def kcross(WA, WB):
    """Split-half cross-fitted cyclic share: <curl Y_A, curl Y_B>_w / <Y_A, Y_B>_w. Independent vote halves, so
    noise cancels in expectation (no binomial or BT assumption about the noise)."""
    n = WA.shape[0]
    NA, NB_ = WA + WA.T, WB + WB.T
    iu = np.triu_indices(n, 1)
    m = (NA[iu] > 0) & (NB_[iu] > 0)
    if m.sum() < 3:
        return np.nan, np.nan
    i, j = iu[0][m], iu[1][m]
    w = (NA + NB_)[i, j]
    YA, rA = curl_resid(WA, w, i, j, n)
    YB, rB = curl_resid(WB, w, i, j, n)
    return float((w * rA * rB).sum()), float((w * YA * YB).sum())


def kcross_null(WA, WB, rng, nb):
    s = bt_fit(WA + WB)
    S = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
    iu = np.triu_indices(WA.shape[0], 1)
    out = []
    for _ in range(nb):
        Ws = []
        for W in (WA, WB):
            N = (W + W.T)[iu].astype(int)
            Wb = np.zeros_like(W); k = rng.binomial(N, S[iu]); Wb[iu] = k; Wb[(iu[1], iu[0])] = N - k
            Ws.append(Wb)
        a, b = kcross(*Ws)
        out.append((a, b))
    return float(np.nanmean([a for a, b in out])), float(np.nanmean([b for a, b in out]))


def majority_stats(W):
    N = W + W.T
    n = W.shape[0]
    comp = N > 0
    win = (W > W.T) & comp
    tie = (W == W.T) & comp
    strict_cw = any(all(win[i, j] for j in range(n) if j != i and comp[i, j]) and comp[i].sum() == n - 1 for i in range(n))
    weak_cw = any(all((win[i, j] or tie[i, j]) for j in range(n) if j != i) and comp[i].sum() == n - 1 for i in range(n))
    # directed 3-cycles of the strict majority digraph / triangles of strictly decided pairs
    M = win.astype(float)
    U = (win | win.T).astype(float)
    cyc = int(round(np.trace(M @ M @ M) / 3))
    tot = int(round(np.trace(U @ U @ U) / 6))
    return dict(strict_cw=bool(strict_cw), weak_cw=bool(weak_cw), cyc_triads=cyc, triads=tot)


def maximal_lottery(P):
    from scipy.optimize import linprog
    n = P.shape[0]
    A = P - 0.5
    # max v s.t. (A^T p)_j >= v  ->  min -v ; -A^T p + v <= 0
    c = np.zeros(n + 1); c[-1] = -1
    Aub = np.hstack([-A.T, np.ones((n, 1))])
    res = linprog(c, A_ub=Aub, b_ub=np.zeros(n), A_eq=np.hstack([np.ones((1, n)), [[0]]]), b_eq=[1],
                  bounds=[(0, None)] * n + [(None, None)], method="highs")
    return res.x[:n] if res.success else np.full(n, np.nan)


def model_level_extra(W):
    N = W + W.T
    P = np.where(N > 0, (W + 0.0) / np.maximum(N, 1), 0.5)
    np.fill_diagonal(P, 0.5)
    ml = maximal_lottery(P)
    borda = P.mean(1)
    bw = int(np.argmax(borda))
    supp = ml > 1e-7
    return dict(borda_outside_ml=bool(not supp[bw]), ml_support=int(supp.sum()),
                l1_borda_ml=float(np.abs(np.eye(len(ml))[bw] - ml).sum()))


def analyse(W, rng, nb, extra=False):
    o = majority_stats(W)
    o["kappa"] = kappa(W)
    if extra:
        o.update(model_level_extra(W))
    s = bt_fit(W)
    N = W + W.T
    S = 1 / (1 + np.exp(-(s[:, None] - s[None, :])))
    iu = np.triu_indices(W.shape[0], 1)
    ks, nocw, ct = [], [], []
    for _ in range(nb):
        Wb = np.zeros_like(W)
        wins = rng.binomial(N[iu].astype(int), S[iu])
        Wb[iu] = wins; Wb[(iu[1], iu[0])] = N[iu] - wins
        ks.append(kappa(Wb))
        mb = majority_stats(Wb)
        nocw.append(not mb["strict_cw"]); ct.append(mb["cyc_triads"])
    o["kappa_null_mean"] = float(np.nanmean(ks)); o["kappa_null_sd"] = float(np.nanstd(ks))
    o["kappa_p"] = float((np.sum(np.array(ks) >= o["kappa"]) + 1) / (nb + 1))
    o["nocw_null"] = float(np.mean(nocw)); o["cyc_triads_null"] = float(np.mean(ct))
    return o


def tables(rows, crit):
    """returns per prompt: model-level W (6x6), image-level W, and per-language model-level W."""
    models = sorted({r["model1"] for r in rows} | {r["model2"] for r in rows})
    mi = {m: k for k, m in enumerate(models)}
    byp = defaultdict(list)
    for r in rows:
        byp[r["prompt"]].append(r)
    out = {}
    dropped = kept = 0
    for p, rs in byp.items():
        Wm = np.zeros((len(models), len(models)))
        imgs = sorted({r["image1_path"] for r in rs} | {r["image2_path"] for r in rs})
        ii = {m: k for k, m in enumerate(imgs)}
        Wi = np.zeros((len(imgs), len(imgs)))
        lang = defaultdict(lambda: np.zeros((len(models), len(models))))
        WmA, WmB, WiA, WiB = (np.zeros_like(Wm), np.zeros_like(Wm), np.zeros_like(Wi), np.zeros_like(Wi))
        for r in rs:
            a, b = mi[r["model1"]], mi[r["model2"]]
            v1, v2 = int(r["votes_image1"]), int(r["votes_image2"])
            Wm[a, b] += v1; Wm[b, a] += v2
            x, y = ii[r["image1_path"]], ii[r["image2_path"]]
            Wi[x, y] += v1; Wi[y, x] += v2
            if r.get("detailed_results"):
                try:
                    dj = json.loads(r["detailed_results"])
                    if isinstance(dj, str):
                        dj = json.loads(dj)
                    votes = dj.get("votes", []) if isinstance(dj, dict) else dj
                except Exception:
                    votes = []
                p1, p2 = r["image1_path"], r["image2_path"]
                b1, b2 = p1.split("/")[-1], p2.split("/")[-1]
                m1, m2 = p1.split("/")[0].replace("_", "-"), p2.split("/")[0].replace("_", "-")
                sides = []
                for v in votes:
                    if isinstance(v, str):
                        try:
                            v = json.loads(v)
                        except Exception:
                            v = None
                    if not isinstance(v, dict):
                        sides.append(None); continue
                    vf = v.get("votedFor", "")
                    vb, vm = vf.split("/")[-1], vf.split("/")[0].replace("_", "-")
                    lg = (v.get("userDetails") or {}).get("language", "?")
                    if vf == p1:
                        sd = 1
                    elif vf == p2:
                        sd = 2
                    elif b1 != b2 and vb == b1:
                        sd = 1
                    elif b1 != b2 and vb == b2:
                        sd = 2
                    else:
                        o1, o2 = m1.startswith(vm[:2]), m2.startswith(vm[:2])
                        sd = 1 if (o1 and not o2) else 2 if (o2 and not o1) else None
                    sides.append((sd, lg))
                c1 = sum(1 for x in sides if x and x[0] == 1); c2 = sum(1 for x in sides if x and x[0] == 2)
                if c1 == v1 and c2 == v2:
                    # exact consistency with the published counts: use every vote of this row
                    for sd, lg in [q for q in sides if q and q[0] in (1, 2)]:
                        half = SPLIT_RNG.random() < 0.5
                        if sd == 1:
                            lang[lg][a, b] += 1; (WmA if half else WmB)[a, b] += 1; (WiA if half else WiB)[x, y] += 1
                        else:
                            lang[lg][b, a] += 1; (WmA if half else WmB)[b, a] += 1; (WiA if half else WiB)[y, x] += 1
                    kept += c1 + c2
                else:
                    dropped += v1 + v2
        out[p] = dict(Wm=Wm, Wi=Wi, lang=dict(lang), WmA=WmA, WmB=WmB, WiA=WiA, WiB=WiB)
    log(crit, "prompts", len(out), "models", models, "lang votes kept", kept, "dropped", dropped)
    return models, out


def main():
    t0 = time.time()
    rng = np.random.default_rng(0)
    data = {}
    for c in CRITS:
        try:
            data[c] = tables(load(c), c)
        except Exception:
            log("LOAD FAIL", c, traceback.format_exc())
    rows_out = []
    summ = {}
    for c, (models, tabs) in data.items():
        recs = []
        for p, t in tabs.items():
            try:
                m = analyse(t["Wm"], rng, NB, extra=True)
                im = analyse(t["Wi"], rng, max(NB // 4, 20))
                mxa, mxb = kcross(t["WmA"], t["WmB"]); mna, mnb = kcross_null(t["WmA"], t["WmB"], rng, 40)
                ixa, ixb = kcross(t["WiA"], t["WiB"]); ina, inb = kcross_null(t["WiA"], t["WiB"], rng, 20)
                m.update(xnum=mxa, xden=mxb, xnum_null=mna, xden_null=mnb, split_votes=float(t["WmA"].sum() + t["WmB"].sum()))
                im.update(xnum=ixa, xden=ixb, xnum_null=ina, xden_null=inb)
                rec = dict(crit=c, prompt=p, **{"m_" + k: v for k, v in m.items()}, **{"i_" + k: v for k, v in im.items()},
                           m_votes=float(t["Wm"].sum()), i_n=int(t["Wi"].shape[0]))
                recs.append(rec)
            except Exception:
                log("prompt fail", c, p[:40], traceback.format_exc()[-300:])
        rows_out += recs
        if recs:
            f = lambda k: np.array([r[k] for r in recs], dtype=float)
            summ[c] = dict(prompts=len(recs),
                           model_no_strict_cw=float(1 - f("m_strict_cw").mean()), model_no_strict_cw_null=float(f("m_nocw_null").mean()),
                           model_no_weak_cw=float(1 - f("m_weak_cw").mean()),
                           model_cyc_triads=float(f("m_cyc_triads").sum()), model_cyc_triads_null=float(f("m_cyc_triads_null").sum()),
                           model_kappa_mean=float(np.nanmean(f("m_kappa"))), model_kappa_null_mean=float(np.nanmean(f("m_kappa_null_mean"))),
                           model_kappa_p_lt_005_share=float(np.mean(f("m_kappa_p") < 0.05)),
                           model_borda_outside_ml=float(f("m_borda_outside_ml").mean()),
                           image_cyc_triad_rate=float(f("i_cyc_triads").sum() / max(f("i_triads").sum(), 1)),
                           image_cyc_triad_rate_null=float(f("i_cyc_triads_null").sum() / max(f("i_triads").sum(), 1)),
                           image_kappa_mean=float(np.nanmean(f("i_kappa"))), image_kappa_null_mean=float(np.nanmean(f("i_kappa_null_mean"))),
                           image_kappa_p_lt_005_share=float(np.mean(f("i_kappa_p") < 0.05)))
            for lv in ("m", "i"):
                num, den, nn_, nd_ = f(lv + "_xnum"), f(lv + "_xden"), f(lv + "_xnum_null"), f(lv + "_xden_null")
                ok = np.isfinite(num) & np.isfinite(den) & np.isfinite(nn_)
                bs = []
                idx = np.where(ok)[0]
                for _ in range(2000):
                    b = rng.choice(idx, len(idx))
                    bs.append(num[b].sum() / den[b].sum())
                summ[c][lv + "_cross_curl_share"] = float(num[ok].sum() / den[ok].sum()) if ok.any() else None
                summ[c][lv + "_cross_curl_share_ci"] = [float(np.quantile(bs, .025)), float(np.quantile(bs, .975))] if ok.any() else None
                summ[c][lv + "_cross_curl_share_null"] = float(nn_[ok].sum() / nd_[ok].sum()) if ok.any() else None
                summ[c][lv + "_cross_curl_prompts"] = int(ok.sum())
            summ[c]["split_votes_matched"] = float(f("m_split_votes").sum())
            log(c, json.dumps(summ[c]))
    # criteria pooled vs within (model level), prompts present in all criteria
    pool = []
    if len(data) == 3:
        common = set.intersection(*[set(data[c][1]) for c in CRITS])
        same_models = all(data[c][0] == data[CRITS[0]][0] for c in CRITS)
        for p in sorted(common):
            if not same_models:
                break
            Ws = [data[c][1][p]["Wm"] for c in CRITS]
            Wp = sum(Ws)
            ap = analyse(Wp, rng, NB, extra=True)
            ex_w = [(lambda a: a["kappa"] - a["kappa_null_mean"])(analyse(W, rng, NB)) for W in Ws]
            signs = [np.sign(W - W.T) for W in Ws]
            maj = np.sign(sum(signs))  # 3-criterion majority relation
            Wmaj = np.where(maj > 0, 1.0, 0.0) + np.where(maj == 0, 0.5, 0.0)
            np.fill_diagonal(Wmaj, 0)
            mm = majority_stats(Wmaj)
            pool.append(dict(prompt=p, pooled_excess=ap["kappa"] - ap["kappa_null_mean"], within_excess_mean=float(np.mean(ex_w)),
                             pooled_no_strict_cw=not ap["strict_cw"], pooled_nocw_null=ap["nocw_null"],
                             pooled_borda_outside_ml=ap["borda_outside_ml"],
                             crit_majority_no_strict_cw=not mm["strict_cw"], crit_majority_cyc_triads=mm["cyc_triads"]))
        if pool:
            g = np.array([r["pooled_excess"] - r["within_excess_mean"] for r in pool])
            g = g[np.isfinite(g)]; bs = [rng.choice(g, len(g)).mean() for _ in range(2000)] if len(g) else [np.nan]
            summ["criteria_pooling"] = dict(prompts=len(pool), gain_mean=float(np.nanmean(g)), gain_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))],
                                            pooled_no_strict_cw=float(np.mean([r["pooled_no_strict_cw"] for r in pool])),
                                            pooled_no_strict_cw_null=float(np.mean([r["pooled_nocw_null"] for r in pool])),
                                            crit_majority_no_strict_cw=float(np.mean([r["crit_majority_no_strict_cw"] for r in pool])),
                                            crit_majority_cyc_triads=int(sum(r["crit_majority_cyc_triads"] for r in pool)))
            log("criteria_pooling", json.dumps(summ["criteria_pooling"]))
    # language groups (style): per prompt, groups with >= 15 votes per model pair on average
    lg = []
    if "style" in data:
        for p, t in data["style"][1].items():
            L = t["lang"]
            if not L:
                continue
            tot = sum(L.values())
            ap = analyse(tot, rng, NB // 2)
            for name, W in L.items():
                nn = (W + W.T)[np.triu_indices(W.shape[0], 1)]
                if nn.min() < 15:
                    continue
                a = analyse(W, rng, NB // 2)
                lg.append(dict(prompt=p, lang=name, excess=a["kappa"] - a["kappa_null_mean"],
                               pooled_excess=ap["kappa"] - ap["kappa_null_mean"], votes=float(W.sum()), pooled_votes=float(tot.sum())))
        if lg:
            g = np.array([r["pooled_excess"] - r["excess"] for r in lg])
            g = g[np.isfinite(g)]; bs = [rng.choice(g, len(g)).mean() for _ in range(2000)] if len(g) else [np.nan]
            summ["language_pooling"] = dict(units=len(lg), langs=sorted({r["lang"] for r in lg}), gain_mean=float(np.nanmean(g)),
                                            gain_ci=[float(np.quantile(bs, .025)), float(np.quantile(bs, .975))])
            log("language_pooling", json.dumps(summ["language_pooling"]))
    import csv
    if rows_out:
        with open(os.path.join(OUT, "rapidata_per_prompt.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys())); w.writeheader(); w.writerows(rows_out)
    for name, rr in [("rapidata_criteria_pooling.csv", pool), ("rapidata_language_pooling.csv", lg)]:
        if rr:
            with open(os.path.join(OUT, name), "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(rr[0].keys())); w.writeheader(); w.writerows(rr)
    metrics = {}
    for c in CRITS:
        if c in summ:
            metrics[f"{c}_model_no_strict_cw"] = summ[c]["model_no_strict_cw"]
            metrics[f"{c}_model_no_strict_cw_null"] = summ[c]["model_no_strict_cw_null"]
            metrics[f"{c}_model_kappa_excess"] = summ[c]["model_kappa_mean"] - summ[c]["model_kappa_null_mean"]
            metrics[f"{c}_image_cyc_triad_rate"] = summ[c]["image_cyc_triad_rate"]
            metrics[f"{c}_image_cyc_triad_rate_null"] = summ[c]["image_cyc_triad_rate_null"]
            metrics[f"{c}_borda_outside_ml"] = summ[c]["model_borda_outside_ml"]
            metrics[f"{c}_model_cross_curl_share"] = summ[c]["m_cross_curl_share"]
            metrics[f"{c}_model_cross_curl_share_null"] = summ[c]["m_cross_curl_share_null"]
            metrics[f"{c}_image_cross_curl_share"] = summ[c]["i_cross_curl_share"]
            metrics[f"{c}_image_cross_curl_share_null"] = summ[c]["i_cross_curl_share_null"]
    if "criteria_pooling" in summ:
        metrics["criteria_pooling_gain"] = summ["criteria_pooling"]["gain_mean"]
        metrics["criteria_majority_no_strict_cw"] = summ["criteria_pooling"]["crit_majority_no_strict_cw"]
    if "language_pooling" in summ:
        metrics["language_pooling_gain"] = summ["language_pooling"]["gain_mean"]
    metrics["cyclic_share_kappa"] = metrics.get("style_model_kappa_excess")
    json.dump(dict(metrics=metrics, summary=summ, seconds=time.time() - t0), open(os.path.join(OUT, "result.json"), "w"), indent=1)
    log("METRICS", json.dumps(metrics))


if __name__ == "__main__":
    main()

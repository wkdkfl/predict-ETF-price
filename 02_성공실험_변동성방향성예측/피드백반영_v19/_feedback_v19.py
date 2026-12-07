# -*- coding: utf-8 -*-
"""v19 — 심사 피드백(이유용 교수 1~4) 대응 재검증.

본 실험(v10, 논문 제4장 제5절)의 표본·피처·모형·하이퍼파라미터·분할·보정·검정을 그대로 두고
아래 항목만 바꿔 결과가 달라지는지 확인한다. 기존 결과 CSV는 건드리지 않는다.

  E1  뉴스 t-1 보수적 재검증      : 감성 통계·임베딩을 1거래일 늦춘다(의사결정 시각 = t일 종가, 뉴스는 t-1일까지)
  E2  결측처리·최신성 민감도      : 직전값 이월(기준) / 0 대체 / 0 대체+결측표시 / 이월+결측표시+경과일 / k일 상한 이월
  E3  경계 퍼지(5일 엠바고)       : 5일 타깃이 다음 구간으로 넘어가는 학습·검증 마지막 5행 제거 (+8-fold WF)
  E4  MZ 보정 위조 검정           : 시험 구간 가격을 무작위 경로로 바꿔도 보정계수가 불변인지 확인
  E5  DM 검정 HAC 시차 민감도     : h = 5(본문) / 10 / 20
  E6  구간 날짜표                 : 학습·보정(검증)·시험, 8-fold WF 학습·시험 구간

기준 환경: PCA_SOLVER=full(결정적). 원 실험(Python 3.7 / scikit-learn 1.0.2)의 auto 솔버는
현재 버전에서 재현되지 않으므로 모든 변형을 같은 결정적 기준선과 비교한다(제5장 제1절 1항과 같은 방식).

실행:  python -X utf8 _feedback_v19.py   (결과: ./results/*.csv, 로그는 표준출력)
"""
from __future__ import annotations

import os
os.environ.setdefault("PCA_SOLVER", "full")

import contextlib, io, math, sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, t as t_dist
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
BASE = HERE.parent
sys.path.insert(0, str(BASE))
OUT = HERE / "results"
OUT.mkdir(exist_ok=True)

import lightgbm as lgb  # noqa: E402
import _run_enhanced_models_v4 as V4  # noqa: E402
import _regime_fixes_v7 as R7  # noqa: E402
from _trading_days import trading_day_mask  # noqa: E402

SEED, N_BOOT, BLOCK, H = 42, 5000, 10, 5
KW = dict(n_estimators=600, max_depth=5, learning_rate=0.04, subsample=0.8,
          colsample_bytree=0.6, reg_lambda=5.0, random_state=SEED,
          n_jobs=4, verbose=-1, deterministic=True, force_row_wise=True)
GROUPS = ["AR_Only", "Financial_Only", "News_Pure", "AR+News", "Full"]
DM_PAIRS = [("AR_Only", "AR+News"), ("AR_Only", "Full"),
            ("Financial_Only", "Full"), ("News_Pure", "Full")]
BASE_NEWS_COLS = list(V4.NEWS_SENT_COLS)  # 원본 16개 (news_age 추가 전)


# ---------------------------------------------------------------------------
# 데이터 로더 변형
# ---------------------------------------------------------------------------
def _news_dates(mc):
    sub = "USD" if mc == "US" else "UK"
    d = pd.read_csv(BASE / sub / "news_embeddings_dates.csv")["date"]
    return set(pd.to_datetime(d))


def make_loader(variant: str, price_noise_from=None):
    """variant 별 load_market 대체 함수. 반환 형식은 원본 load_market 과 같다."""

    def load(mc):
        sub = "USD" if mc == "US" else "UK"
        df = pd.read_csv(BASE / sub / f"{mc}_research_enhanced.csv")
        df["Date"] = pd.to_datetime(df["Date"])
        df = df.sort_values("Date").reset_index(drop=True)
        emb = np.load(BASE / sub / "news_embeddings_daily_aligned.npy")

        # 실제 뉴스일(달력일) → 거래일 기준 '새 뉴스 도착' 여부와 경과 거래일
        nd = _news_dates(mc)
        last_news = df["Date"].where(df["Date"].isin(nd)).ffill()
        m = trading_day_mask(df, mc).values
        df, emb, last_news = df.loc[m].reset_index(drop=True), emb[m], last_news[m].reset_index(drop=True)
        prev_td = df["Date"].shift(1)
        fresh = (last_news.notna() & (last_news > prev_td.fillna(pd.Timestamp("1900-01-01")))).values
        age = np.full(len(df), np.nan)
        k = None
        for i in range(len(df)):
            if fresh[i]:
                k = 0
            elif k is not None:
                k += 1
            age[i] = np.nan if k is None else k
        C = [c for c in BASE_NEWS_COLS if c in df.columns]

        if variant == "base":
            pass
        elif variant == "lag1":
            df[C] = df[C].shift(1).fillna(0.0)
            emb = np.vstack([np.zeros((1, emb.shape[1]), emb.dtype), emb[:-1]])
        elif variant in ("zero", "zero_ind"):
            stale = ~fresh
            df.loc[stale, C] = 0.0
            emb = emb.copy(); emb[stale] = 0.0
            df["news_available"] = fresh.astype(float) if variant == "zero_ind" else 0.0
        elif variant == "ffill_ind_age":
            df["news_available"] = fresh.astype(float)
            df["news_age"] = np.log1p(np.nan_to_num(age, nan=999.0))
        elif variant.startswith("cap"):
            kmax = int(variant[3:])
            keep = (~np.isnan(age)) & (age < kmax)
            stale = ~keep
            df.loc[stale, C] = 0.0
            emb = emb.copy(); emb[stale] = 0.0
            df["news_available"] = keep.astype(float)
        else:
            raise ValueError(variant)

        if price_noise_from is not None:   # E4: 시험 구간 가격을 무작위 경로로 교체
            rng = np.random.RandomState(123)
            p = df["ETF"].astype(float).values.copy()
            idx = np.where(df["Date"].values >= np.datetime64(price_noise_from))[0]
            for j in idx:
                p[j] = p[j - 1] * math.exp(rng.normal(0, 0.03))
            df["ETF"] = p
        load.fresh_share = None
        return df, emb

    return load


def build_frames(variant="base", price_noise_from=None):
    if variant == "ffill_ind_age" and "news_age" not in V4.NEWS_SENT_COLS:
        V4.NEWS_SENT_COLS.append("news_age")
    elif variant != "ffill_ind_age" and "news_age" in V4.NEWS_SENT_COLS:
        V4.NEWS_SENT_COLS.remove("news_age")
    R7.load_market = make_loader(variant, price_noise_from)
    out = {}
    with contextlib.redirect_stdout(io.StringIO()):
        for mc in ["US", "UK"]:
            out[mc] = R7.prep(mc)
    return out


def groups(built):
    (US, ku, au), (UK, kk, ak) = built["US"], built["UK"]
    common = [c for c in ku if c in kk]
    NC = V4.NEWS_SENT_COLS
    emb_c = [c for c in common if c.startswith("emb_pc")]
    sent_c = [c for c in common if c in NC]
    ar_c = [c for c in common if c in au and c in ak]
    fin_c = [c for c in common if c not in emb_c + sent_c + ar_c]
    return {"AR_Only": ar_c, "Financial_Only": fin_c, "News_Pure": sent_c + emb_c,
            "AR+News": ar_c + sent_c + emb_c, "Full": common}


# ---------------------------------------------------------------------------
# 검정 도구 (본문 _final_v10.py 와 동일)
# ---------------------------------------------------------------------------
def block_boot(y, p, fn):
    rng = np.random.RandomState(SEED)
    n = len(y); nb = max(1, n // BLOCK); out = []
    for _ in range(N_BOOT):
        st = rng.randint(0, max(1, n - BLOCK + 1), nb)
        idx = np.concatenate([np.arange(s, min(s + BLOCK, n)) for s in st])[:n]
        try:
            out.append(fn(y[idx], p[idx]))
        except Exception:
            pass
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def dm_test(y, p1, p2, h=H):
    d = (y - p1) ** 2 - (y - p2) ** 2
    n = len(d); md = d.mean()
    g = [((d - md) @ (d - md)) / n] + [((d[k:] - md) @ (d[:-k] - md)) / n for k in range(1, h)]
    var = (g[0] + 2 * sum(g[1:])) / n
    if var <= 0:
        return 0.0, 1.0
    s = md / math.sqrt(var) * math.sqrt((n + 1 - 2 * h + h * (h - 1) / n) / n)
    return float(s), float(2 * (1 - t_dist.cdf(abs(s), df=n - 1)))


# ---------------------------------------------------------------------------
# 본 실험 프로토콜 (pooled 학습 + 검증 구간 MZ 보정), purge 옵션
# ---------------------------------------------------------------------------
def masks(s, cut_tr, cut_te, purge):
    d = s["Date"]
    tr = (d < cut_tr).values.copy(); va = ((d >= cut_tr) & (d < cut_te)).values.copy()
    te = (d >= cut_te).values
    if purge:
        tr[np.where(tr)[0][-purge:]] = False   # 타깃(t+1..t+5)이 검증 구간으로 넘어가는 행
        va[np.where(va)[0][-purge:]] = False   # 타깃이 시험 구간으로 넘어가는 행
    return tr, va, te


def run_protocol(built, purge=0, do_dir=True, groups_only=None, boot=True):
    frames = {m: built[m][0] for m in ["US", "UK"]}
    G = groups(built)
    cut_te = min(s["Date"].iloc[int(len(s) * 0.85)] for s in frames.values())
    cut_tr = min(s["Date"].iloc[int(len(s) * 0.70)] for s in frames.values())
    rows, preds, cal_info = [], {}, {}
    for gname in (groups_only or GROUPS):
        F = G[gname]
        Z, MK = {}, {}
        for m, s in frames.items():
            tr, va, te = masks(s, cut_tr, cut_te, purge)
            Z[m] = StandardScaler().fit(s[F].values[tr]).transform(s[F].values)
            MK[m] = (tr, va, te)
        for m in ["US", "UK"]:
            o = "UK" if m == "US" else "US"
            s, so = frames[m], frames[o]
            tr, va, te = MK[m]; tro = MK[o][0]
            y, past = s["vol5"].values, s["rv5_past"].values
            yo, pasto = so["vol5"].values, so["rv5_past"].values
            mdl = lgb.LGBMRegressor(**KW).fit(np.vstack([Z[m][tr], Z[o][tro]]),
                                              np.concatenate([(y - past)[tr], (yo - pasto)[tro]]))
            p_va = mdl.predict(Z[m][va]) + past[va]
            p_te = mdl.predict(Z[m][te]) + past[te]
            cal = LinearRegression().fit(p_va.reshape(-1, 1), y[va])
            p_cal = cal.predict(p_te.reshape(-1, 1))
            r2 = r2_score(y[te], p_cal)
            lo, hi = block_boot(y[te], p_cal, r2_score) if boot else (np.nan, np.nan)
            rec = dict(market=m, group=gname, n_feat=len(F), r2=r2, ci_low=lo, ci_high=hi,
                       r2_uncal=r2_score(y[te], p_te), mz_a=float(cal.intercept_), mz_b=float(cal.coef_[0]),
                       n_train=int(tr.sum()), n_cal=int(va.sum()), n_test=int(te.sum()))
            if do_dir:
                yd = s["dir5"].values.astype(int); ydo = so["dir5"].values.astype(int)
                clf = lgb.LGBMClassifier(**KW).fit(np.vstack([Z[m][tr], Z[o][tro]]),
                                                   np.concatenate([yd[tr], ydo[tro]]))
                pd_te = clf.predict_proba(Z[m][te])[:, 1]
                rec["auc"] = roc_auc_score(yd[te], pd_te)
                rec["auc_lo"], rec["auc_hi"] = (block_boot(yd[te], pd_te, roc_auc_score)
                                                if boot else (np.nan, np.nan))
            rows.append(rec)
            preds[(m, gname)] = (y[te], p_cal)
            cal_info[(m, gname)] = (cal.intercept_, cal.coef_[0])
    dms = []
    for m in ["US", "UK"]:
        for b, c in DM_PAIRS:
            if (m, b) in preds and (m, c) in preds:
                yy, p1 = preds[(m, b)]; _, p2 = preds[(m, c)]
                for h in (5, 10, 20):
                    st, pv = dm_test(yy, p1, p2, h)
                    dms.append(dict(market=m, base=b, model=c, h=h, dm=st, p=pv))
    return pd.DataFrame(rows), pd.DataFrame(dms), dict(cut_tr=cut_tr, cut_te=cut_te), cal_info


# ---------------------------------------------------------------------------
# 8-fold 확장 Walk-Forward (본문 _save_folds_v10.py 와 동일, purge 옵션)
# ---------------------------------------------------------------------------
def walk_forward(built, purge=0, n_folds=8):
    rows = []
    for mc in ["US", "UK"]:
        s, keep, ar_c = built[mc]
        y, past = s["vol5"].values, s["rv5_past"].values
        d = y - past
        n = len(s); mt = int(n * 0.35); fs = (n - mt) // n_folds
        for k in range(n_folds):
            a = mt + k * fs; b = min(a + fs, n)
            tr_end = a - purge
            rec = {"market": mc, "fold": k + 1,
                   "train_start": str(s["Date"].iloc[0].date()),
                   "train_end": str(s["Date"].iloc[tr_end - 1].date()),
                   "test_start": str(s["Date"].iloc[a].date()),
                   "test_end": str(s["Date"].iloc[b - 1].date()),
                   "n_train": tr_end, "n_test": b - a,
                   "level": float(y[a:b].mean()), "disp": float(y[a:b].std())}
            for g, cols in [("AR_Only", ar_c), ("Full", keep)]:
                X = s[cols].values
                sc = StandardScaler().fit(X[:tr_end])
                p = lgb.LGBMRegressor(**KW).fit(sc.transform(X[:tr_end]), d[:tr_end]) \
                       .predict(sc.transform(X[a:b])) + past[a:b]
                rec[g + "_r2"] = float(r2_score(y[a:b], p))
            rows.append(rec)
    return pd.DataFrame(rows)


def fresh_share(variant="base"):
    """학습 구간 내 실제 뉴스 도착 거래일 비율(참고용)."""
    out = {}
    for mc in ["US", "UK"]:
        sub = "USD" if mc == "US" else "UK"
        df = pd.read_csv(BASE / sub / f"{mc}_research_enhanced.csv", usecols=["Date", "ETF"])
        df["Date"] = pd.to_datetime(df["Date"]); df = df.sort_values("Date").reset_index(drop=True)
        nd = _news_dates(mc)
        last = df["Date"].where(df["Date"].isin(nd)).ffill()
        m = trading_day_mask(df, mc).values
        df, last = df.loc[m].reset_index(drop=True), last[m].reset_index(drop=True)
        fresh = last.notna() & (last > df["Date"].shift(1).fillna(pd.Timestamp("1900-01-01")))
        out[mc] = dict(trading_days=len(df), fresh_days=int(fresh.sum()))
    return out


def main():
    print("PCA_SOLVER =", os.environ["PCA_SOLVER"])
    print("실제 뉴스 도착 거래일:", fresh_share())

    # ---------------- E1 / E2 : 뉴스 변형 ----------------
    variants = ["base", "lag1", "zero", "zero_ind", "ffill_ind_age", "cap5", "cap20", "cap60"]
    all_rows, all_dm = [], []
    cache = {}
    for v in variants:
        built = build_frames(v)
        cache[v] = built
        res, dm, cuts, _ = run_protocol(built)
        res.insert(0, "variant", v); dm.insert(0, "variant", v)
        all_rows.append(res); all_dm.append(dm)
        f = res.set_index(["market", "group"])
        print("[%s] US Full R2 %+.3f AR %+.3f | UK Full %+.3f AR %+.3f | US Full AUC %.3f UK %.3f"
              % (v, f.loc[("US", "Full"), "r2"], f.loc[("US", "AR_Only"), "r2"],
                 f.loc[("UK", "Full"), "r2"], f.loc[("UK", "AR_Only"), "r2"],
                 f.loc[("US", "Full"), "auc"], f.loc[("UK", "Full"), "auc"]))
    pd.concat(all_rows).to_csv(OUT / "E1E2_news_variants.csv", index=False, encoding="utf-8-sig")
    pd.concat(all_dm).to_csv(OUT / "E1E2_news_variants_dm.csv", index=False, encoding="utf-8-sig")

    # ---------------- E3 : 경계 퍼지 ----------------
    base = cache["base"]
    res_p, dm_p, cuts, _ = run_protocol(base, purge=H)
    res_p.insert(0, "variant", "base_purge5"); dm_p.insert(0, "variant", "base_purge5")
    res_p.to_csv(OUT / "E3_purge_main.csv", index=False, encoding="utf-8-sig")
    dm_p.to_csv(OUT / "E3_purge_main_dm.csv", index=False, encoding="utf-8-sig")
    f = res_p.set_index(["market", "group"])
    print("[purge5] US Full %+.3f AR %+.3f | UK Full %+.3f AR %+.3f"
          % (f.loc[("US", "Full"), "r2"], f.loc[("US", "AR_Only"), "r2"],
             f.loc[("UK", "Full"), "r2"], f.loc[("UK", "AR_Only"), "r2"]))
    wf0 = walk_forward(base, purge=0); wf0.insert(0, "purge", 0)
    wf5 = walk_forward(base, purge=H); wf5.insert(0, "purge", H)
    wf = pd.concat([wf0, wf5]); wf.to_csv(OUT / "E3E6_walkforward_folds.csv", index=False, encoding="utf-8-sig")
    corr_rows = []
    for pg, t in wf.groupby("purge"):
        for scope, tt in [("US", t[t.market == "US"]), ("UK", t[t.market == "UK"]), ("ALL", t)]:
            for col in ["AR_Only_r2", "Full_r2"]:
                r1, p1 = pearsonr(tt["disp"], tt[col]); r2_, p2 = pearsonr(tt["level"], tt[col])
                corr_rows.append(dict(purge=pg, scope=scope, model=col, n=len(tt),
                                      mean_r2=tt[col].mean(), pos=(tt[col] > 0).sum(),
                                      r_disp=r1, p_disp=p1, r_level=r2_, p_level=p2))
    cr = pd.DataFrame(corr_rows); cr.to_csv(OUT / "E3_walkforward_corr.csv", index=False, encoding="utf-8-sig")
    print(cr.to_string())

    # ---------------- E4 : MZ 보정 위조 검정 ----------------
    e4 = []
    for pg in (0, H):
        _, _, cuts, cal0 = run_protocol(base, purge=pg, do_dir=False, groups_only=["AR_Only", "Full"], boot=False)
        noisy = build_frames("base", price_noise_from=cuts["cut_te"])
        _, _, _, cal1 = run_protocol(noisy, purge=pg, do_dir=False, groups_only=["AR_Only", "Full"], boot=False)
        for key in cal0:
            a0, b0 = cal0[key]; a1, b1 = cal1[key]
            e4.append(dict(purge=pg, market=key[0], group=key[1], a_orig=a0, b_orig=b0,
                           a_noise=a1, b_noise=b1, max_abs_diff=max(abs(a0 - a1), abs(b0 - b1))))
    e4 = pd.DataFrame(e4); e4.to_csv(OUT / "E4_mz_falsification.csv", index=False, encoding="utf-8-sig")
    print(e4.to_string())

    # ---------------- E6 : 본 실험 구간 날짜 ----------------
    rows = []
    for mc in ["US", "UK"]:
        s = base[mc][0]
        for pg in (0, H):
            tr, va, te = masks(s, cuts["cut_tr"], cuts["cut_te"], pg)
            for nm, mk in [("train", tr), ("calibration(val)", va), ("test", te)]:
                d = s["Date"][mk]
                rows.append(dict(purge=pg, market=mc, segment=nm, start=str(d.min().date()),
                                 end=str(d.max().date()), n=int(mk.sum())))
    pd.DataFrame(rows).to_csv(OUT / "E6_main_split_dates.csv", index=False, encoding="utf-8-sig")
    print(pd.DataFrame(rows).to_string())
    print("\n완료 ->", OUT)


if __name__ == "__main__":
    main()

# -*- coding: utf-8 -*-
"""v19-E7 — 예측 시계(1·5·10일) 선택을 시험 구간 없이 재현.

<표 11>의 시계 비교는 최종 시험 구간(2024-03-07 이후)의 R²로 계산되었으므로
시계 선택 자체에 시험 구간 정보가 들어갔다. 여기서는 시험 구간 이전 자료만으로
확장 윈도우 5-fold(학습 마지막 h행 퍼지)를 돌려 같은 순서(5일 정점)가 나오는지 확인한다.

모형은 <표 11>과 같이 시장별 단독 학습·타깃 직접 예측(log RV_h), LightGBM 설정은 본 실험과 동일.
"""
from __future__ import annotations

import os
os.environ.setdefault("PCA_SOLVER", "full")
import sys, warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import r2_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import lightgbm as lgb  # noqa: E402
from _feedback_v19 import build_frames, groups, KW  # noqa: E402

N_FOLDS = 5


def main():
    built = build_frames("base")
    G = groups(built)
    frames = {m: built[m][0] for m in ["US", "UK"]}
    cut_te = min(s["Date"].iloc[int(len(s) * 0.85)] for s in frames.values())
    rows = []
    for mc, s in frames.items():
        pre = s[s["Date"] < cut_te].reset_index(drop=True)
        n = len(pre); start = int(n * 0.40); fs = (n - start) // N_FOLDS
        for h in (1, 5, 10):
            y = pre[f"vol{h}"].values
            ok = np.isfinite(y)
            for g in ("AR_Only", "Full"):
                X = pre[G[g]].values
                r2s = []
                for k in range(N_FOLDS):
                    a = start + k * fs; b = min(a + fs, n); tr_end = a - h
                    trm = np.zeros(n, bool); trm[:tr_end] = True; trm &= ok
                    tem = np.zeros(n, bool); tem[a:b] = True; tem &= ok
                    sc = StandardScaler().fit(X[trm])
                    p = lgb.LGBMRegressor(**KW).fit(sc.transform(X[trm]), y[trm]).predict(sc.transform(X[tem]))
                    r2s.append(r2_score(y[tem], p))
                rows.append(dict(market=mc, horizon=h, group=g, mean_r2=float(np.mean(r2s)),
                                 folds=" ".join("%+.3f" % v for v in r2s),
                                 period="%s~%s" % (pre["Date"].iloc[start].date(), pre["Date"].iloc[-1].date())))
                print(mc, h, g, "%+.3f" % np.mean(r2s), rows[-1]["folds"])
    pd.DataFrame(rows).to_csv(HERE / "results" / "E7_horizon_pretest.csv", index=False, encoding="utf-8-sig")


if __name__ == "__main__":
    main()

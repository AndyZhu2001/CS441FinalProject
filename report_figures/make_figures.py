"""Make the two report figures from the unzipped 2026-12-08 handoff package.
Usage: python report_figures/make_figures.py <unzipped package dir> report_figures"""
import sys, pandas as pd, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
pkg, out = sys.argv[1], sys.argv[2]
q = pd.read_csv(f"{pkg}/results/test_quarters.csv"); q["feature_set"]=q.feature_set.astype(str)
p = pd.read_csv(f"{pkg}/results/test_predictions.csv"); p["feature_set"]=p.feature_set.astype(str)
iv = pd.read_csv(f"{pkg}/results/test_paired_intervals.csv")
# Fig 1: test MAE gain vs baseline with 95% CI, learned models
v = iv[(iv.comparison=="vs_baseline")].copy()
v["gain"]=-v["diff"]; v["lo"]=-v.ci_high; v["hi"]=-v.ci_low
v=v.sort_values("gain")
fig,ax=plt.subplots(figsize=(8.5,6))
y=range(len(v))
col=["#c0392b" if a=="mlp [14]" else "#34495e" for a in v.a]
ax.hlines(list(y),v.lo,v.hi,colors=col)
ax.scatter(v.gain,y,c=col,zorder=3)
ax.axvline(0,color="gray",ls="--",lw=1)
ax.set_yticks(list(y)); ax.set_yticklabels(v.a)
ax.set_xlabel("gain in bps (positive = lower MAE than baseline), 95% block-bootstrap CI")
ax.set_title("Test MAE gain vs 5-day mean (red = validation-selected primary)")
fig.tight_layout(); fig.savefig(f"{out}/test_gain_intervals.png",dpi=160)
# Fig 2: daily truth vs primary and baseline
m=p[(p.model=="mlp")&(p.feature_set=="14")].set_index("target_date")
b=p[p.model=="baseline_mean5"].set_index("target_date")
fig,ax=plt.subplots(figsize=(10,4))
x=pd.to_datetime(m.index)
ax.plot(x,m.y_true,color="#bbbbbb",lw=1,label="actual next-day range")
ax.plot(x,b.loc[m.index,"y_pred"],color="#2980b9",lw=1.2,label="baseline_mean5")
ax.plot(x,m.y_pred,color="#c0392b",lw=1.4,label="MLP [14]")
ax.set_ylabel("bps of log range"); ax.legend(frameon=False); ax.set_title("2026 test period (Jan 2 to Oct 30), 209 sessions")
fig.tight_layout(); fig.savefig(f"{out}/test_timeseries.png",dpi=160)

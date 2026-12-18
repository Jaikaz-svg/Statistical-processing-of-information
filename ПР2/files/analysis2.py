# -*- coding: utf-8 -*-
"""Практическое задание №2. Статистическая проверка критериев (Статистическая обработка информации).
Данные: World Bank, World Development Indicators (перекрёстные данные по странам, не временные ряды).
  NY.GDP.PCAP.CD  ВВП на душу населения, текущие долл. США
  SP.DYN.TFRT.IN  суммарный коэффициент рождаемости, детей на женщину
  IT.NET.USER.ZS  доля пользователей интернета, % населения
  SP.DYN.LE00.IN  ожидаемая продолжительность жизни при рождении, лет
Запуск в Google Colab: загрузить в левую панель «Файлы» CSV из четырёх архивов Всемирного банка
(API_<код>_DS2_...csv и любой один Metadata_Country_API_...csv) и выполнить скрипт целиком.
"""
import glob, json, itertools, numpy as np, pandas as pd
import os
import matplotlib.pyplot as plt
from scipy import stats

Y, Y0, ALPHA = "2022", "2000", 0.05
plt.rcParams.update({"font.family": "DejaVu Serif", "font.size": 11, "axes.grid": True, "grid.alpha": .3,
                     "figure.facecolor": "white", "axes.facecolor": "white"})
C = ["#1f4e79", "#c55a11", "#548235", "#7f6000", "#7030a0", "#2e75b6", "#a5a5a5"]
RU = {"Europe & Central Asia": "Европа и Центр. Азия", "Sub-Saharan Africa": "Африка к югу от Сахары",
      "Latin America & Caribbean": "Лат. Америка и Карибы", "East Asia & Pacific": "Вост. Азия и Тихий океан",
      "Middle East & North Africa": "Бл. Восток и Сев. Африка", "South Asia": "Южная Азия", "North America": "Северная Америка"}
R = {}

def load(code):
    d = pd.read_csv(glob.glob(f"API_{code}_DS2*.csv")[0], skiprows=4)
    return d.loc[:, ~d.columns.str.startswith("Unnamed")]
meta = pd.read_csv(sorted(glob.glob("Metadata_Country_API_*.csv"))[0])
meta = meta[["Country Code", "Region", "IncomeGroup"]]
def prep(code, years):
    d = load(code).merge(meta, on="Country Code")
    d = d[d.Region.notna()]          # убираем агрегаты (World, Euro area и т.п.)
    return d[["Country Name", "Country Code", "Region", "IncomeGroup"] + years]
gdp, tfr, net, le = prep("NY.GDP.PCAP.CD", [Y]), prep("SP.DYN.TFRT.IN", [Y0, Y]), prep("IT.NET.USER.ZS", [Y]), prep("SP.DYN.LE00.IN", [Y])
R["n_countries"] = len(gdp)
R["avail"] = {"gdp": int(gdp[Y].notna().sum()), "tfr0": int(tfr[Y0].notna().sum()), "tfr1": int(tfr[Y].notna().sum()),
              "net": int(net[Y].notna().sum()), "le": int(le[Y].notna().sum())}

# ---------- единая подготовленная таблица ----------
D = gdp.rename(columns={Y: "GDP"})
D = D.merge(tfr[["Country Code", Y0, Y]].rename(columns={Y0: "TFR_2000", Y: "TFR_2022"}), on="Country Code")
D = D.merge(net[["Country Code", Y]].rename(columns={Y: "NET"}), on="Country Code")
D = D.merge(le[["Country Code", Y]].rename(columns={Y: "LE"}), on="Country Code")
D["lnGDP"] = np.log(D.GDP)
D.to_csv("prepared_data2.csv", index=False)
show = D[["Country Name", "Region", "GDP", "NET", "TFR_2000", "TFR_2022", "LE"]]
R["t_prep"] = pd.concat([show.head(5), show.tail(5)]).round(2).astype(object).where(lambda t: t.notna(), "–").astype(str).values.tolist()

def desc(x):
    x = np.asarray(x, float)
    return dict(n=len(x), mean=x.mean(), median=np.median(x), std=x.std(ddof=1), min=x.min(), max=x.max(),
                q1=np.percentile(x, 25), q3=np.percentile(x, 75))
def shap(x):
    w = stats.shapiro(x); return dict(W=w.statistic, p=w.pvalue, n=len(x))

# =====================================================================
# А. t-критерий (независимые выборки): ln(ВВП на душу), Европа и Центр. Азия и Африка к югу от Сахары
# =====================================================================
g = D.dropna(subset=["GDP"])
gx = g[g.Region == "Sub-Saharan Africa"]; gy = g[g.Region == "Europe & Central Asia"]      # X – меньшая выборка
x, y = gx.lnGDP.values, gy.lnGDP.values; m, n = len(x), len(y)
A = dict(m=m, n=n, desc_x=desc(x), desc_y=desc(y), desc_x_raw=desc(gx.GDP), desc_y_raw=desc(gy.GDP),
         sh_x=shap(x), sh_y=shap(y), sh_x_raw=shap(gx.GDP), sh_y_raw=shap(gy.GDP))
F = x.var(ddof=1) / y.var(ddof=1); cdf = stats.f.cdf(F, m-1, n-1)
A["F"] = dict(F=F, df1=m-1, df2=n-1, cdf=cdf, p=2*min(cdf, 1-cdf), crit_lo=stats.f.ppf(ALPHA/2, m-1, n-1), crit_hi=stats.f.ppf(1-ALPHA/2, m-1, n-1))
t = stats.ttest_ind(x, y, equal_var=True, alternative="two-sided")
sp = np.sqrt(((m-1)*x.var(ddof=1)+(n-1)*y.var(ddof=1))/(m+n-2)); dm = x.mean()-y.mean(); se = sp*np.sqrt(1/m+1/n)
tc = stats.t.ppf(1-ALPHA/2, m+n-2)
A["t"] = dict(t=t.statistic, df=m+n-2, p=t.pvalue, sp=sp, diff=dm, se=se, tcrit=tc, ci=(dm-tc*se, dm+tc*se), d=dm/sp,
              ratio=np.exp(dm), ratio_ci=(np.exp(dm-tc*se), np.exp(dm+tc*se)))
tw = stats.ttest_ind(x, y, equal_var=False); A["welch"] = dict(t=tw.statistic, p=tw.pvalue)
u = stats.norm.ppf(1-ALPHA/2); sz = np.sqrt(x.var(ddof=1)/m+y.var(ddof=1)/n)
A["z"] = dict(u=u, se=sz, ci=(dm-u*sz, dm+u*sz), zero_in=bool(dm-u*sz <= 0 <= dm+u*sz))
mw = stats.mannwhitneyu(gx.GDP, gy.GDP, use_continuity=True, alternative="two-sided", method="auto")
A["mw"] = dict(U=mw.statistic, p=mw.pvalue, cles=mw.statistic/(m*n), median_x=float(gx.GDP.median()), median_y=float(gy.GDP.median()))
R["A"] = A

# =====================================================================
# Б. Вилкоксон (связные выборки): суммарный коэффициент рождаемости 2000 и 2022
# =====================================================================
b = D.dropna(subset=["TFR_2000", "TFR_2022"]); x0, x1 = b.TFR_2000.values, b.TFR_2022.values; dif = x1-x0; nb = len(b)
B = dict(n=nb, desc0=desc(x0), desc1=desc(x1), descd=desc(dif), sh_d=shap(dif), sh_0=shap(x0), sh_1=shap(x1),
         n_neg=int((dif < 0).sum()), n_pos=int((dif > 0).sum()), n_zero=int((dif == 0).sum()),
         top_drop=b.assign(d=dif).nsmallest(3, "d")[["Country Name", "d"]].round(2).values.tolist(),
         top_rise=b.assign(d=dif).nlargest(3, "d")[["Country Name", "d"]].round(2).values.tolist())
w2 = stats.wilcoxon(x0, x1, zero_method="wilcox", correction=False, alternative="two-sided", method="auto")
w1 = stats.wilcoxon(x0, x1, zero_method="wilcox", correction=False, alternative="greater", method="auto")
nz = dif[dif != 0]; rk = stats.rankdata(np.abs(nz)); wp = rk[nz > 0].sum(); wm = rk[nz < 0].sum()
B["w"] = dict(stat=w2.statistic, p=w2.pvalue, p_greater=w1.pvalue, Wplus=wp, Wminus=wm, nz=len(nz),
              z=(min(wp, wm)-len(nz)*(len(nz)+1)/4)/np.sqrt(len(nz)*(len(nz)+1)*(2*len(nz)+1)/24), rbc=(wm-wp)/(wm+wp))
tr = stats.ttest_rel(x0, x1)
B["trel"] = dict(t=tr.statistic, df=nb-1, p=tr.pvalue, dbar=dif.mean(), sd=dif.std(ddof=1),
                 ci=tuple(np.array(stats.t.interval(1-ALPHA, nb-1, loc=dif.mean(), scale=stats.sem(dif)))))
R["B"] = B

# =====================================================================
# В. Краскел–Уоллис: доля пользователей интернета по регионам, 2022
# =====================================================================
c = D.dropna(subset=["NET"]); reg_n = c.groupby("Region").NET.count()
R["C_counts"] = {k: int(v) for k, v in reg_n.items()}
regs = [r for r in reg_n.index if reg_n[r] >= 5]                      # группы менее 5 стран исключаем
cc = c[c.Region.isin(regs)]; samples = [cc[cc.Region == r].NET.values for r in regs]; N = len(cc); k = len(regs)
kw = stats.kruskal(*samples, nan_policy="propagate")
Cc = dict(N=N, k=k, regs=regs, excluded=[r for r in reg_n.index if reg_n[r] < 5], H=kw.statistic, df=k-1, p=kw.pvalue,
          crit=stats.chi2.ppf(1-ALPHA, k-1), eps2=(kw.statistic-k+1)/(N-k),
          table=[[r, len(s), np.median(s), np.percentile(s, 25), np.percentile(s, 75), stats.shapiro(s).pvalue] for r, s in zip(regs, samples)])
Cc["table"].sort(key=lambda r: -r[2]); Cc["regs_sorted"] = [r[0] for r in Cc["table"]]
pairs = []
for a_, b_ in itertools.combinations(regs, 2):
    r_ = stats.mannwhitneyu(cc[cc.Region == a_].NET, cc[cc.Region == b_].NET, use_continuity=True, alternative="two-sided", method="auto")
    pairs.append([a_, b_, r_.statistic, r_.pvalue])
for p_ in pairs: p_.append(min(1.0, p_[3]*len(pairs)))
Cc["pairs"] = pairs; Cc["n_pairs"] = len(pairs); Cc["n_sig_pairs"] = int(sum(p_[4] < ALPHA for p_ in pairs))
sx = cc[cc.Region == "Sub-Saharan Africa"].NET; sy = cc[cc.Region == "Europe & Central Asia"].NET
mw2 = stats.mannwhitneyu(sx, sy, use_continuity=True, alternative="two-sided", method="auto")
Cc["mw_eu_ssa"] = dict(U=mw2.statistic, p=mw2.pvalue, m=len(sx), n=len(sy), med_x=float(sx.median()), med_y=float(sy.median()),
                       tt_p=stats.ttest_ind(sx, sy, equal_var=False).pvalue, lev_p=stats.levene(sx, sy).pvalue)
R["C"] = Cc

# =====================================================================
# Г. Спирмен и Кендалл: ВВП на душу и ожидаемая продолжительность жизни, 2022
# =====================================================================
d_ = D.dropna(subset=["GDP", "LE"]); nd = len(d_)
sr = stats.spearmanr(d_.GDP, d_.LE, axis=0, nan_policy="propagate", alternative="two-sided")
sr1 = stats.spearmanr(d_.GDP, d_.LE, alternative="greater")
kt = stats.kendalltau(d_.GDP, d_.LE, nan_policy="propagate", method="auto", variant="b", alternative="two-sided")
Dd = dict(n=nd, rho=sr.statistic, p_rho=sr.pvalue, p_rho_greater=sr1.pvalue, tau=kt.statistic, p_tau=kt.pvalue,
          t_rho=sr.statistic*np.sqrt((nd-2)/(1-sr.statistic**2)), tcrit=stats.t.ppf(1-ALPHA/2, nd-2),
          within=[])
for r in ["Europe & Central Asia", "Sub-Saharan Africa", "Latin America & Caribbean", "East Asia & Pacific", "Middle East & North Africa"]:
    s = d_[d_.Region == r]; a_ = stats.spearmanr(s.GDP, s.LE); b_ = stats.kendalltau(s.GDP, s.LE)
    Dd["within"].append([r, len(s), a_.statistic, a_.pvalue, b_.statistic, b_.pvalue])
lo = d_.loc[d_.LE.idxmin()]; d2 = d_.drop(d_.LE.idxmin())
Dd["lowest"] = [lo["Country Name"], lo.LE, lo.GDP]
a2 = stats.spearmanr(d2.GDP, d2.LE); b2 = stats.kendalltau(d2.GDP, d2.LE)
Dd["no_low"] = dict(n=len(d2), rho=a2.statistic, p_rho=a2.pvalue, tau=b2.statistic, p_tau=b2.pvalue)
R["D"] = Dd

# ---------- графики ----------
os.makedirs("fig", exist_ok=True)
def save(name): plt.tight_layout(); plt.savefig(f"fig/{name}.png", dpi=200, bbox_inches="tight"); plt.show(); plt.close()
# A
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
gl, gr = "Африка к югу от Сахары", "Европа и Центр. Азия"
for ax, (xs, ys, xl, tt) in zip(axs, [(gx.GDP, gy.GDP, "ВВП на душу населения, долл. США", "Исходная шкала"), (gx.lnGDP, gy.lnGDP, "ln (ВВП на душу населения)", "Логарифмическая шкала")]):
    bins = np.histogram_bin_edges(np.concatenate([xs, ys]), bins=14)
    ax.hist(xs, bins=bins, alpha=.75, color=C[1], label=f"{gl} (n={m})", edgecolor="white")
    ax.hist(ys, bins=bins, alpha=.75, color=C[0], label=f"{gr} (n={n})", edgecolor="white")
    ax.set_xlabel(xl); ax.set_ylabel("Число стран"); ax.set_title(tt); ax.legend(fontsize=8)
save("A_hist")
# Б
fig, axs = plt.subplots(1, 2, figsize=(11, 4.6))
axs[0].scatter(x0, x1, s=16, color=C[0], label="Страны"); lim = [0.8, 8.5]; axs[0].plot(lim, lim, color=C[1], ls="--", label="Линия y = x (без изменений)")
axs[0].set_xlabel("Коэффициент рождаемости, 2000 г."); axs[0].set_ylabel("Коэффициент рождаемости, 2022 г."); axs[0].legend(fontsize=8)
axs[1].hist(dif, bins=18, color=C[0], edgecolor="white", label="Разности (2022 − 2000)"); axs[1].axvline(0, color=C[1], ls="--", label="Нулевое изменение")
axs[1].set_xlabel("Изменение коэффициента рождаемости, детей на женщину"); axs[1].set_ylabel("Число стран"); axs[1].legend(fontsize=8)
save("B_fig")
# В
fig, ax = plt.subplots(figsize=(9.5, 5)); order = Cc["regs_sorted"][::-1]
bp = ax.boxplot([cc[cc.Region == r].NET for r in order], vert=False, patch_artist=True, tick_labels=[f"{RU[r]} (n={reg_n[r]})" for r in order], medianprops=dict(color=C[1], lw=2))
for p_ in bp["boxes"]: p_.set_facecolor("#9dc3e6")
ax.set_xlabel("Доля пользователей интернета, % населения, 2022 г."); plt.yticks(fontsize=9); save("C_box")
# Г
fig, ax = plt.subplots(figsize=(9, 5.4))
for r, col in zip(RU, C):
    s = d_[d_.Region == r]; ax.scatter(s.GDP, s.LE, s=22, color=col, label=f"{RU[r]} (n={len(s)})", alpha=.85)
ax.set_xscale("log"); ax.set_xlabel("ВВП на душу населения, долл. США (логарифмическая шкала)"); ax.set_ylabel("Ожидаемая продолжительность жизни, лет")
ax.legend(fontsize=8, loc="lower right"); save("D_scatter")

def conv(o):
    if isinstance(o, (np.floating, np.integer)): return o.item()
    if isinstance(o, np.bool_): return bool(o)
    if isinstance(o, np.ndarray): return o.tolist()
    raise TypeError(type(o))
json.dump(R, open("results2.json", "w"), default=conv, ensure_ascii=False, indent=1)
print(json.dumps({k: R[k] for k in ["avail", "A", "B", "C_counts", "C", "D"]}, default=conv, ensure_ascii=False)[:6000])

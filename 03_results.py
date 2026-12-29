"""
Этап 3: результаты на тесте, анализ ошибок, объяснимость модели, ограничения.
Правила:
  * Модель выбрана по кросс-валидации на обучении (Random Forest), ДО просмотра теста.
  * Порог принятия решения выбираем по обучающим данным (out-of-fold предсказания), а не по тесту.
  * Тест считаем ОДИН раз. После этого ничего не подгоняем.
"""
import os, json, warnings
HERE = os.path.dirname(os.path.abspath(__file__))   # папка, где лежит этот скрипт (пути относительные, работает на любом компьютере)
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.dummy import DummyClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.metrics import (confusion_matrix, roc_auc_score, average_precision_score, precision_score,
                             recall_score, f1_score, balanced_accuracy_score, roc_curve, precision_recall_curve)
from sklearn.inspection import permutation_importance, PartialDependenceDisplay
import features  # нужен, чтобы joblib смог загрузить модель (там лежит add_features)

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "output")   # все результаты пишутся сюда, файлы приложения не затрагиваются
RES, FIG, MOD = (os.path.join(OUT, d) for d in ("results", "figures", "models"))
RS = 42

train = pd.read_csv(os.path.join(OUT, "data", "train.csv"))
test = pd.read_csv(os.path.join(OUT, "data", "test.csv"))
X_tr, y_tr = train.drop(columns=["failure"]), train["failure"]
X_te, y_te = test.drop(columns=["failure"]), test["failure"]

rf = joblib.load(os.path.join(MOD, "RandomForest.joblib"))
lr = joblib.load(os.path.join(MOD, "LogisticRegression.joblib"))
dummy = DummyClassifier(strategy="prior").fit(X_tr, y_tr)

lines = []
def log(s=""):
    print(s); lines.append(str(s))

# ------------------------------------------------------------ 1) Порог по обучающим данным
skf = StratifiedKFold(5, shuffle=True, random_state=RS)
def pick_threshold(model):
    """Порог, максимизирующий F1 на out-of-fold предсказаниях ОБУЧАЮЩЕЙ выборки."""
    oof = cross_val_predict(model, X_tr, y_tr, cv=skf, method="predict_proba")[:, 1]
    p, r, t = precision_recall_curve(y_tr, oof)
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1[:-1])])

thr = {"RandomForest": pick_threshold(rf), "LogisticRegression": pick_threshold(lr), "Dummy": 0.5}
log("=== ПОРОГИ (выбраны по обучающей выборке, максимум F1) ===")
for k, v in thr.items():
    log(f"{k:20s} порог = {v:.3f}")

# ------------------------------------------------------------ 2) Тест — один раз
probs = {"RandomForest": rf.predict_proba(X_te)[:, 1],
         "LogisticRegression": lr.predict_proba(X_te)[:, 1],
         "Dummy": dummy.predict_proba(X_te)[:, 1]}

def metrics(y, p, t):
    pred = (p >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    return {"roc_auc": roc_auc_score(y, p), "pr_auc": average_precision_score(y, p),
            "precision": precision_score(y, pred, zero_division=0), "recall": recall_score(y, pred),
            "f1": f1_score(y, pred, zero_division=0), "bal_acc": balanced_accuracy_score(y, pred),
            "TN": int(tn), "FP": int(fp), "FN": int(fn), "TP": int(tp)}

test_res = {k: metrics(y_te, probs[k], thr[k]) for k in probs}
tbl = pd.DataFrame(test_res).T
log("\n=== РЕЗУЛЬТАТЫ НА ТЕСТЕ (2000 строк, 68 отказов; считается один раз) ===")
log(tbl.round(4).to_string())
tbl.to_csv(os.path.join(RES, "test_results.csv"))

# Доверительный интервал (bootstrap, 1000 повторов) для финальной модели
rng = np.random.default_rng(RS)
n = len(y_te); yv = y_te.values; pv = probs["RandomForest"]
boot = {"pr_auc": [], "recall": [], "precision": []}
for _ in range(1000):
    idx = rng.integers(0, n, n)
    if yv[idx].sum() == 0:
        continue
    m = metrics(yv[idx], pv[idx], thr["RandomForest"])
    for k in boot:
        boot[k].append(m[k])
log("\n=== 95% доверительный интервал для Random Forest (bootstrap, 1000 повторов) ===")
ci = {}
for k, v in boot.items():
    lo, hi = np.percentile(v, [2.5, 97.5])
    ci[k] = (float(lo), float(hi))
    log(f"{k:10s} [{lo:.3f}; {hi:.3f}]")

# ------------------------------------------------------------ 3) Графики результатов
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

# Матрица ошибок
cm = confusion_matrix(y_te, (probs["RandomForest"] >= thr["RandomForest"]).astype(int))
fig, ax = plt.subplots(figsize=(5, 4.5))
ax.imshow(cm, cmap="Greys")
for i in range(2):
    for j in range(2):
        ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=16,
                color="white" if cm[i, j] > cm.max() / 2 else "black")
ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
ax.set_xticklabels(["Нет отказа", "Отказ"]); ax.set_yticklabels(["Нет отказа", "Отказ"])
ax.set_xlabel("Предсказание модели"); ax.set_ylabel("Реальность")
ax.set_title("Матрица ошибок, Random Forest (тест)")
ax.grid(False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "07_confusion_matrix.png"), dpi=150); plt.close(fig)

# ROC и PR кривые
styles = {"RandomForest": ("black", "-"), "LogisticRegression": ("0.45", "--"), "Dummy": ("0.7", ":")}
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5))
for k, (c, ls) in styles.items():
    fpr, tpr, _ = roc_curve(y_te, probs[k])
    axes[0].plot(fpr, tpr, color=c, ls=ls, lw=2, label=f"{k} (AUC={test_res[k]['roc_auc']:.3f})")
    p, r, _ = precision_recall_curve(y_te, probs[k])
    axes[1].plot(r, p, color=c, ls=ls, lw=2, label=f"{k} (PR-AUC={test_res[k]['pr_auc']:.3f})")
axes[0].set_xlabel("Доля ложных тревог (FPR)"); axes[0].set_ylabel("Доля найденных отказов (TPR)")
axes[0].set_title("ROC-кривая (тест)"); axes[0].legend(loc="lower right", fontsize=8)
axes[1].set_xlabel("Recall (доля найденных отказов)"); axes[1].set_ylabel("Precision (доля верных тревог)")
axes[1].set_title("PR-кривая (тест)"); axes[1].legend(loc="upper right", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "08_roc_pr_curves.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------ 4) Анализ ошибок по подгруппам
pred_rf = (probs["RandomForest"] >= thr["RandomForest"]).astype(int)
df = X_te.copy(); df["y"] = y_te.values; df["pred"] = pred_rf
df["tool_wear_bin"] = pd.cut(df["tool_wear_min"], [-1, 100, 200, 300], labels=["0-100", "101-200", ">200"])
df["rpm_bin"] = pd.cut(df["rpm"], [0, 1400, 1800, 5000], labels=["<1400", "1400-1800", ">1800"])
df["torque_bin"] = pd.cut(df["torque_Nm"], [0, 20, 60, 200], labels=["<20", "20-60", ">60"])

def subgroup_table(col):
    rows = []
    for g, d in df.groupby(col, observed=True):
        pos = int((d.y == 1).sum()); tp = int(((d.y == 1) & (d.pred == 1)).sum())
        fn = pos - tp; fp = int(((d.y == 0) & (d.pred == 1)).sum())
        rows.append({"группа": g, "строк": len(d), "отказов": pos, "найдено": tp, "пропущено": fn,
                     "ложных тревог": fp, "recall": round(tp / pos, 3) if pos else np.nan})
    return pd.DataFrame(rows)

log("\n=== АНАЛИЗ ОШИБОК ПО ПОДГРУППАМ (Random Forest, тест) ===")
all_sub = []
for col, title in [("type", "Тип изделия"), ("tool_wear_bin", "Износ инструмента, мин"),
                   ("rpm_bin", "Обороты, rpm"), ("torque_bin", "Момент, Нм")]:
    t = subgroup_table(col)
    log(f"\n-- {title} --"); log(t.to_string(index=False))
    t.insert(0, "признак", title); all_sub.append(t)
pd.concat(all_sub).to_csv(os.path.join(RES, "error_by_subgroup.csv"), index=False)

fn_df = df[(df.y == 1) & (df.pred == 0)]
log("\n-- Пропущенные отказы (FN): средние значения против найденных (TP) --")
tp_df = df[(df.y == 1) & (df.pred == 1)]
cols = ["air_temp_K", "process_temp_K", "rpm", "torque_Nm", "tool_wear_min"]
log(pd.DataFrame({"FN (пропущены)": fn_df[cols].mean(), "TP (найдены)": tp_df[cols].mean()}).round(1).to_string())

# ------------------------------------------------------------ 5) Объяснимость: Permutation importance и PDP
pi = permutation_importance(rf, X_te, y_te, scoring="average_precision", n_repeats=10, random_state=RS, n_jobs=1)
imp = pd.DataFrame({"признак": X_te.columns, "падение PR-AUC": pi.importances_mean, "std": pi.importances_std})
imp = imp.sort_values("падение PR-AUC", ascending=False)
log("\n=== ВАЖНОСТЬ ПРИЗНАКОВ (permutation importance на тесте, 10 повторов) ===")
log(imp.round(4).to_string(index=False))
imp.to_csv(os.path.join(RES, "permutation_importance.csv"), index=False)

fig, ax = plt.subplots(figsize=(6.5, 4))
d = imp.iloc[::-1]
ax.barh(d["признак"], d["падение PR-AUC"], xerr=d["std"], color="0.45", edgecolor="black")
ax.set_xlabel("Падение PR-AUC при перемешивании признака")
ax.set_title("Важность признаков (permutation importance, тест)")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "09_permutation_importance.png"), dpi=150); plt.close(fig)

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
X_pdp = X_tr.sample(1500, random_state=RS).copy()
X_pdp[cols] = X_pdp[cols].astype(float)   # PDP не принимает целые числа
disp = PartialDependenceDisplay.from_estimator(rf, X_pdp,
                                               ["tool_wear_min", "torque_Nm", "rpm"],
                                               grid_resolution=30, ax=ax,
                                               line_kw={"color": "black"})
for a in disp.axes_.ravel():
    a.set_ylabel("Вероятность отказа"); a.grid(True, alpha=0.3)
fig.suptitle("Частичная зависимость (PDP): как признак влияет на вероятность отказа")
fig.tight_layout(); fig.savefig(os.path.join(FIG, "10_pdp.png"), dpi=150); plt.close(fig)

# ------------------------------------------------------------ 6) Измеренные ограничения: шум датчиков
num_cols = cols
sd = X_tr[num_cols].std()
log("\n=== УСТОЙЧИВОСТЬ К ШУМУ ДАТЧИКОВ (Random Forest, тест; шум = доля от std признака) ===")
noise_rows = []
for lvl in [0.0, 0.1, 0.25, 0.5]:
    vals = []
    for s in range(5):
        r = np.random.default_rng(100 + s)
        Xn = X_te.copy()
        for c in num_cols:
            Xn[c] = Xn[c] + r.normal(0, lvl * sd[c], len(Xn))
        m = metrics(y_te, rf.predict_proba(Xn)[:, 1], thr["RandomForest"])
        vals.append((m["pr_auc"], m["recall"], m["precision"]))
    v = np.mean(vals, axis=0)
    noise_rows.append({"шум (доля std)": lvl, "PR-AUC": round(v[0], 3), "recall": round(v[1], 3), "precision": round(v[2], 3)})
noise = pd.DataFrame(noise_rows)
log(noise.to_string(index=False))
noise.to_csv(os.path.join(RES, "noise_robustness.csv"), index=False)

# ------------------------------------------------------------ 7) Сохранение итогов
final = {"threshold_rf": thr["RandomForest"], "test": test_res["RandomForest"],
         "ci95": ci, "train_rows": len(train), "test_rows": len(test)}
with open(os.path.join(RES, "final_metrics.json"), "w", encoding="utf-8") as f:
    json.dump(final, f, ensure_ascii=False, indent=2, default=float)
with open(os.path.join(RES, "stage3_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))
print("Готово.")

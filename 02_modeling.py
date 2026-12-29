"""
Этап 2: Pipeline, базовая модель, две модели, подбор гиперпараметров, сравнение по кросс-валидации.
ВАЖНО: используем ТОЛЬКО train.csv. Тест (test.csv) здесь не открывается.

Схема:
  1) Pipeline = [добавить признаки] -> [импьютер + масштабирование + one-hot] -> [модель].
     Всё обучается только на обучающей части каждого фолда, поэтому утечки данных нет.
  2) Модели: Dummy (базовая линия), Logistic Regression, Random Forest.
  3) Гиперпараметры подбираем 5-кратной стратифицированной CV по метрике PR-AUC (average_precision).
  4) Финальное сравнение: 5 фолдов x 3 повтора, показываем среднее ± std и train vs validation.
"""
import os, json, time, warnings
HERE = os.path.dirname(os.path.abspath(__file__))   # папка, где лежит этот скрипт (пути относительные, работает на любом компьютере)
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, FunctionTransformer
from sklearn.impute import SimpleImputer
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, RepeatedStratifiedKFold, GridSearchCV, cross_validate
from features import add_features, NUM_ALL, CAT_COLS

warnings.filterwarnings("ignore")
OUT_DIR = os.path.join(HERE, "output")   # все результаты пишутся сюда, файлы приложения не затрагиваются
RES_DIR = os.path.join(OUT_DIR, "results")
MOD_DIR = os.path.join(OUT_DIR, "models")
FIG_DIR = os.path.join(OUT_DIR, "figures")
for d in (RES_DIR, MOD_DIR, FIG_DIR):
    os.makedirs(d, exist_ok=True)
RANDOM_STATE = 42

train = pd.read_csv(os.path.join(OUT_DIR, "data", "train.csv"))
X = train.drop(columns=["failure"])
y = train["failure"]
print(f"Обучающая выборка: {X.shape}, отказов: {y.sum()} ({y.mean()*100:.2f}%)")


def make_pipeline(model):
    """Собирает Pipeline: признаки -> предобработка -> модель."""
    pre = ColumnTransformer([
        ("num", Pipeline([("imp", SimpleImputer(strategy="median")),          # защита от пропусков
                          ("sc", StandardScaler())]), NUM_ALL),                  # масштабирование чисел
        ("cat", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),  # L/M/H -> 0/1
    ])
    return Pipeline([("features", FunctionTransformer(add_features)),
                     ("pre", pre),
                     ("model", model)])


# ------------------------------------------------------------ Модели и сетки гиперпараметров
dummy = make_pipeline(DummyClassifier(strategy="prior"))
lr = make_pipeline(LogisticRegression(max_iter=2000, class_weight="balanced", random_state=RANDOM_STATE))
rf = make_pipeline(RandomForestClassifier(n_estimators=150, class_weight="balanced_subsample",
                                          random_state=RANDOM_STATE, n_jobs=1))

grids = {
    "LogisticRegression": (lr, {"model__C": [0.01, 0.1, 1, 10, 100]}),
    "RandomForest": (rf, {"model__max_depth": [6, 10, None],
                          "model__min_samples_leaf": [1, 5]}),
}

# ------------------------------------------------------------ Подбор гиперпараметров (5-fold CV, метрика PR-AUC)
tune_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
best_models, best_params, tuning_tables = {}, {}, {}
for name, (pipe, grid) in grids.items():
    t0 = time.time()
    gs = GridSearchCV(pipe, grid, cv=tune_cv, scoring="average_precision", n_jobs=1, refit=True)
    gs.fit(X, y)
    best_models[name] = gs.best_estimator_
    best_params[name] = {k.replace("model__", ""): v for k, v in gs.best_params_.items()}
    tbl = pd.DataFrame(gs.cv_results_)[["params", "mean_test_score", "std_test_score"]]
    tbl["params"] = tbl["params"].astype(str)
    tuning_tables[name] = tbl.sort_values("mean_test_score", ascending=False)
    print(f"{name}: лучшие параметры {best_params[name]}, PR-AUC (CV) = {gs.best_score_:.4f}  [{time.time()-t0:.0f} c]")

with open(os.path.join(RES_DIR, "best_params.json"), "w", encoding="utf-8") as f:
    json.dump(best_params, f, ensure_ascii=False, indent=2, default=str)
pd.concat({k: v for k, v in tuning_tables.items()}).to_csv(os.path.join(RES_DIR, "tuning_grid_results.csv"))

# ------------------------------------------------------------ Финальное сравнение: 5 фолдов x 3 повтора
cmp_cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=3, random_state=RANDOM_STATE)
scoring = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "recall": "recall",
           "precision": "precision", "f1": "f1", "bal_acc": "balanced_accuracy"}
models_for_cmp = {"Dummy": dummy, "LogisticRegression": best_models["LogisticRegression"],
                  "RandomForest": best_models["RandomForest"]}

raw_scores, rows = {}, []
for name, pipe in models_for_cmp.items():
    t0 = time.time()
    cv = cross_validate(pipe, X, y, cv=cmp_cv, scoring=scoring, return_train_score=True, n_jobs=1)
    raw_scores[name] = cv
    row = {"model": name}
    for m in scoring:
        row[f"{m}_valid"] = f"{cv['test_' + m].mean():.4f} ± {cv['test_' + m].std():.4f}"
        row[f"{m}_train"] = f"{cv['train_' + m].mean():.4f}"
    rows.append(row)
    print(f"{name}: готово за {time.time()-t0:.0f} c")

summary = pd.DataFrame(rows).set_index("model")
summary.to_csv(os.path.join(RES_DIR, "cv_summary.csv"))

lines = []
def log(s=""):
    print(s); lines.append(s)

log("\n=== СРАВНЕНИЕ ПО КРОСС-ВАЛИДАЦИИ (5 фолдов x 3 повтора = 15 оценок, среднее ± std) ===")
for m in ["pr_auc", "roc_auc", "recall", "precision", "f1", "bal_acc"]:
    log(f"\n-- {m} (valid; в скобках train) --")
    for name in models_for_cmp:
        log(f"{name:20s} {summary.loc[name, m + '_valid']}   (train {summary.loc[name, m + '_train']})")
log("\n=== ЛУЧШИЕ ГИПЕРПАРАМЕТРЫ ===")
log(json.dumps(best_params, ensure_ascii=False, default=str))
with open(os.path.join(RES_DIR, "stage2_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# ------------------------------------------------------------ Сохранение моделей (вместе с предобработкой)
for name in ("LogisticRegression", "RandomForest"):
    joblib.dump(best_models[name], os.path.join(MOD_DIR, f"{name}.joblib"))
print("Модели сохранены в", MOD_DIR)

# ------------------------------------------------------------ Графики
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
names = list(models_for_cmp)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

ax = axes[0]
data = [raw_scores[n]["test_pr_auc"] for n in names]
bp = ax.boxplot(data, tick_labels=names, patch_artist=True, medianprops=dict(color="black"))
for patch, c in zip(bp["boxes"], ["0.9", "0.65", "0.4"]):
    patch.set_facecolor(c)
ax.set_title("PR-AUC на валидации (15 оценок CV)")
ax.set_ylabel("PR-AUC")

ax = axes[1]
x = np.arange(len(names)); w = 0.38
tr = [raw_scores[n]["train_pr_auc"].mean() for n in names]
va = [raw_scores[n]["test_pr_auc"].mean() for n in names]
ax.bar(x - w/2, tr, w, label="train", color="0.75", edgecolor="black")
ax.bar(x + w/2, va, w, label="validation", color="0.3", edgecolor="black")
ax.set_xticks(x); ax.set_xticklabels(names)
ax.set_title("PR-AUC: обучение vs валидация (переобучение)")
ax.set_ylabel("PR-AUC"); ax.legend()
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "06_cv_comparison.png"), dpi=150)
plt.close(fig)
print("Готово.")

"""
Этап 1: подготовка данных, разбиение и разведочный анализ (EDA)
Проект: AI4I 2020 Predictive Maintenance, предсказание отказа станка

Порядок действий важен:
  1) Читаем данные и выбрасываем столбцы-идентификаторы и столбцы, которые выдают ответ (утечка данных).
  2) Делим данные на обучающую и тестовую выборки (со стратификацией). К тесту больше не прикасаемся.
  3) EDA делаем ТОЛЬКО на обучающей выборке.
Для валидации внутри обучающей выборки на этапе 2 будем использовать 5-кратную стратифицированную кросс-валидацию.
"""
import os
HERE = os.path.dirname(os.path.abspath(__file__))   # папка, где лежит этот скрипт (пути относительные, работает на любом компьютере)
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")                      # рисуем в файл, окно не открываем
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split

# ------------------------------------------------------------ Настройки (пути и параметры)
RAW_PATH = os.path.join(HERE, "ai4i2020.csv")   # исходный файл, мы его НЕ меняем
OUT_DIR = os.path.join(HERE, "output")   # все результаты пишутся сюда, файлы приложения не затрагиваются
FIG_DIR = os.path.join(OUT_DIR, "figures")
DATA_DIR = os.path.join(OUT_DIR, "data")
os.makedirs(FIG_DIR, exist_ok=True)
os.makedirs(DATA_DIR, exist_ok=True)

RANDOM_STATE = 42    # фиксируем случайность, чтобы разбиение каждый раз было одинаковым
TEST_SIZE = 0.20     # 20% данных уйдёт в тест

# ------------------------------------------------------------ 1) Чтение и очистка столбцов
raw = pd.read_csv(RAW_PATH)

# UDI и Product ID: просто номера, для предсказания бесполезны.
# TWF/HDF/PWF/OSF/RNF: ВИДЫ отказа. Столбец "Machine failure" получается именно из них,
# поэтому они прямо выдают ответ (утечка данных). В реальном приложении их тоже никто не знает заранее.
DROP_COLS = ["UDI", "Product ID", "TWF", "HDF", "PWF", "OSF", "RNF"]
df = raw.drop(columns=DROP_COLS).rename(columns={
    "Type": "type",
    "Air temperature [K]": "air_temp_K",
    "Process temperature [K]": "process_temp_K",
    "Rotational speed [rpm]": "rpm",
    "Torque [Nm]": "torque_Nm",
    "Tool wear [min]": "tool_wear_min",
    "Machine failure": "failure",
})
TARGET = "failure"                                                        # что предсказываем (0 или 1)
NUM_COLS = ["air_temp_K", "process_temp_K", "rpm", "torque_Nm", "tool_wear_min"]   # числовые признаки
CAT_COLS = ["type"]                                                       # категориальный признак (L/M/H)

# ------------------------------------------------------------ 2) Разбиение на обучение и тест
X = df.drop(columns=[TARGET])    # признаки (то, что подаём модели)
y = df[TARGET]                   # ответ (отказ или нет)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=TEST_SIZE,
    stratify=y,                  # сохраняем долю отказов (~3,4%) и в обучении, и в тесте
    random_state=RANDOM_STATE,
)
train = X_train.assign(failure=y_train)
test = X_test.assign(failure=y_test)
train.to_csv(os.path.join(DATA_DIR, "train.csv"), index=False)
test.to_csv(os.path.join(DATA_DIR, "test.csv"), index=False)

lines = []
def log(s=""):
    """Печатаем на экран и одновременно запоминаем, чтобы сохранить в eda_summary.txt."""
    print(s)
    lines.append(s)

log("=== РАЗБИЕНИЕ ДАННЫХ ===")
log(f"Исходные данные: {raw.shape[0]} строк, {raw.shape[1]} столбцов")
log(f"Удалённые столбцы: {DROP_COLS}")
log(f"Очищенные данные: {df.shape[0]} строк, {df.shape[1]} столбцов (6 признаков + цель)")
log(f"random_state={RANDOM_STATE}, доля теста={TEST_SIZE}, стратификация по цели (stratify=y)")
log(f"Обучающая выборка: {len(train)} строк, отказов = {train.failure.sum()} ({train.failure.mean()*100:.2f}%)")
log(f"Тестовая выборка:  {len(test)} строк, отказов = {test.failure.sum()} ({test.failure.mean()*100:.2f}%)")

# ------------------------------------------------------------ 3) EDA (только обучающая выборка)
log("\n=== EDA (ТОЛЬКО ОБУЧАЮЩАЯ ВЫБОРКА) ===")
log("\n-- Пропущенные значения --")
log(train.isna().sum().to_string())

log("\n-- Распределение цели --")
vc = train.failure.value_counts()
log(f"Нет отказа (0): {vc[0]}  ({vc[0]/len(train)*100:.2f}%)")
log(f"Есть отказ (1): {vc[1]}  ({vc[1]/len(train)*100:.2f}%)")
log(f"Дисбаланс: на 1 отказ приходится {vc[0]/vc[1]:.1f} исправных записей")
log(f"Модель, которая всегда говорит «нет отказа», имеет accuracy {vc[0]/len(train)*100:.2f}% -> accuracy вводит в заблуждение")

log("\n-- Сводка по числовым признакам --")
log(train[NUM_COLS].describe().T.round(2).to_string())

log("\n-- Тип изделия (L/M/H): количество и доля отказов --")
t = train.groupby("type")["failure"].agg(["count", "sum", "mean"])
t["mean"] = (t["mean"] * 100).round(2)
t.columns = ["записей", "отказов", "доля_отказов_%"]
log(t.to_string())

log("\n-- Выбросы (правило 1,5*IQR) --")
for c in NUM_COLS:
    q1, q3 = train[c].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr          # границы «нормальных» значений
    n = ((train[c] < lo) | (train[c] > hi)).sum()
    log(f"{c:15s} границы=[{lo:.1f}, {hi:.1f}]  выбросов={n} ({n/len(train)*100:.2f}%)")

log("\n-- Среднее значение признаков по классам --")
log(train.groupby("failure")[NUM_COLS].mean().round(2).T.to_string())

corr = train[NUM_COLS + ["failure"]].corr().round(3)
log("\n-- Матрица корреляций (Пирсон) --")
log(corr.to_string())
log("\n-- Корреляция с целью (по модулю) --")
log(corr["failure"].drop("failure").sort_values(key=abs, ascending=False).to_string())

with open(os.path.join(OUT_DIR, "eda_summary.txt"), "w", encoding="utf-8") as f:
    f.write("\n".join(lines))

# ------------------------------------------------------------ Графики
# Для чёрно-белой печати: оттенки серого, разные стили линий.
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})
C0, C1 = "0.55", "0.1"

# График 1: баланс классов
fig, ax = plt.subplots(figsize=(5, 4))
bars = ax.bar(["Нет отказа (0)", "Есть отказ (1)"], [vc[0], vc[1]],
              color=[C0, C1], edgecolor="black")
for b, v in zip(bars, [vc[0], vc[1]]):
    ax.text(b.get_x() + b.get_width() / 2, v, f"{v}\n({v/len(train)*100:.1f}%)",
            ha="center", va="bottom")
ax.set_ylim(0, vc[0] * 1.15)
ax.set_title("Распределение цели в обучающей выборке")
ax.set_ylabel("Количество записей")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "01_class_balance.png"), dpi=150)
plt.close(fig)

# График 2: гистограммы признаков по классам
fig, axes = plt.subplots(2, 3, figsize=(12, 7))
for ax, c in zip(axes.ravel(), NUM_COLS):
    bins = np.histogram_bin_edges(train[c], bins=30)
    ax.hist(train.loc[train.failure == 0, c], bins=bins, density=True,
            histtype="stepfilled", color=C0, alpha=0.6, label="Нет отказа")
    ax.hist(train.loc[train.failure == 1, c], bins=bins, density=True,
            histtype="step", color=C1, linewidth=2, linestyle="--", label="Есть отказ")
    ax.set_title(c)
    ax.set_xlabel(c)
    ax.set_ylabel("Плотность")
    ax.legend(fontsize=8)
axes.ravel()[-1].axis("off")
fig.suptitle("Распределение числовых признаков по классам (обучающая выборка)")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "02_histograms_by_class.png"), dpi=150)
plt.close(fig)

# График 3: «ящики с усами» (выбросы)
fig, axes = plt.subplots(1, 5, figsize=(14, 4))
for ax, c in zip(axes, NUM_COLS):
    ax.boxplot(train[c], vert=True, patch_artist=True,
               boxprops=dict(facecolor="0.8"), medianprops=dict(color="black"))
    ax.set_title(c, fontsize=9)
    ax.set_xticks([])
fig.suptitle("Ящики с усами: проверка выбросов (обучающая выборка)")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "03_boxplots.png"), dpi=150)
plt.close(fig)

# График 4: тепловая карта корреляций
fig, ax = plt.subplots(figsize=(6.5, 5.5))
im = ax.imshow(corr.values, cmap="Greys", vmin=-1, vmax=1)
ax.set_xticks(range(len(corr)))
ax.set_yticks(range(len(corr)))
ax.set_xticklabels(corr.columns, rotation=45, ha="right")
ax.set_yticklabels(corr.index)
for i in range(len(corr)):
    for j in range(len(corr)):
        v = corr.values[i, j]
        ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                color="white" if abs(v) > 0.5 else "black", fontsize=8)
ax.grid(False)
fig.colorbar(im, ax=ax, fraction=0.046)
ax.set_title("Матрица корреляций (Пирсон, обучающая выборка)")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "04_correlation.png"), dpi=150)
plt.close(fig)

# График 5: доля отказов по типу изделия
fig, ax = plt.subplots(figsize=(5, 4))
order = ["L", "M", "H"]
rates = [train.loc[train.type == k, "failure"].mean() * 100 for k in order]
bars = ax.bar(order, rates, color=["0.75", "0.5", "0.25"], edgecolor="black")
for b, r in zip(bars, rates):
    ax.text(b.get_x() + b.get_width() / 2, r, f"{r:.2f}%", ha="center", va="bottom")
ax.set_xlabel("Тип качества изделия")
ax.set_ylabel("Доля отказов (%)")
ax.set_ylim(0, max(rates) * 1.25)
ax.set_title("Доля отказов по типу изделия (обучающая выборка)")
fig.tight_layout()
fig.savefig(os.path.join(FIG_DIR, "05_failure_by_type.png"), dpi=150)
plt.close(fig)

print("\nГотово. Папка с результатами:", OUT_DIR)

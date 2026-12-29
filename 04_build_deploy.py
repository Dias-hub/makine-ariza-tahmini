"""
Этап 4a: собираем папку deploy/ для сервера: модель, model_info.json (метрики, примеры, ограничения), иконки.
Все цифры берутся из результатов этапов 2-3, ничего не придумываем руками.
"""
import os, json, shutil, math, warnings
HERE = os.path.dirname(os.path.abspath(__file__))   # папка, где лежит этот скрипт (пути относительные, работает на любом компьютере)
import numpy as np
import pandas as pd
import joblib
from PIL import Image, ImageDraw
import features  # нужен для joblib

warnings.filterwarnings("ignore")
OUT = os.path.join(HERE, "output")   # все результаты пишутся сюда, файлы приложения не затрагиваются
DEP = os.path.join(OUT, "deploy")
os.makedirs(os.path.join(DEP, "models"), exist_ok=True)
os.makedirs(os.path.join(DEP, "static", "icons"), exist_ok=True)

# ---------------------------------------------------------------- модель (сжатая копия) + код признаков
rf = joblib.load(os.path.join(OUT, "models", "RandomForest.joblib"))
joblib.dump(rf, os.path.join(DEP, "models", "RandomForest.joblib"), compress=3)
shutil.copy(os.path.join(HERE, "features.py"), os.path.join(DEP, "features.py"))

# ---------------------------------------------------------------- данные для приложения
train = pd.read_csv(os.path.join(OUT, "data", "train.csv"))
test = pd.read_csv(os.path.join(OUT, "data", "test.csv"))
final = json.load(open(os.path.join(OUT, "results", "final_metrics.json"), encoding="utf-8"))
tr = pd.read_csv(os.path.join(OUT, "results", "test_results.csv"), index_col=0)
imp = pd.read_csv(os.path.join(OUT, "results", "permutation_importance.csv"))
noise = pd.read_csv(os.path.join(OUT, "results", "noise_robustness.csv"))
sub = pd.read_csv(os.path.join(OUT, "results", "error_by_subgroup.csv"))
num = ["air_temp_K", "process_temp_K", "rpm", "torque_Nm", "tool_wear_min"]

ranges = {c: {"min": float(train[c].min()), "max": float(train[c].max()),
              "median": float(train[c].median())} for c in num}

# Измеренные ограничения (из анализа ошибок на тесте)
def lim(feature_name, group):
    r = sub[(sub["признак"] == feature_name) & (sub["группа"].astype(str) == group)].iloc[0]
    return {"failures": int(r["отказов"]), "found": int(r["найдено"]), "recall": float(r["recall"])}
limits = {"rpm_mid": lim("Обороты, rpm", "1400-1800"), "wear_high": lim("Износ инструмента, мин", ">200")}

# Примеры для демонстрации: реальные строки из ТЕСТА (только для показа в приложении)
p_te = rf.predict_proba(test.drop(columns=["failure"]))[:, 1]
t = test.assign(p=p_te)
def row_to_preset(r):
    return {"type": r["type"], "air_temp_K": round(float(r["air_temp_K"]), 1),
            "process_temp_K": round(float(r["process_temp_K"]), 1), "rpm": int(r["rpm"]),
            "torque_Nm": round(float(r["torque_Nm"]), 1), "tool_wear_min": int(r["tool_wear_min"]),
            "model_p": round(float(r["p"]), 3), "real_failure": int(r["failure"])}
normal = t[(t.failure == 0) & (t.p < 0.02)]
med = normal[num].median()
r_norm = normal.iloc[((normal[num] - med).abs() / train[num].std()).sum(axis=1).argmin()]
r_wear = t[(t.failure == 1) & (t.p > 0.85) & (t.tool_wear_min >= 210)].sort_values("p", ascending=False).iloc[0]
r_torq = t[(t.failure == 1) & (t.p > 0.85) & (t.torque_Nm >= 62)].sort_values("p", ascending=False).iloc[0]
presets = {"normal": row_to_preset(r_norm), "wear": row_to_preset(r_wear), "torque": row_to_preset(r_torq)}

noise_list = [{"noise": float(r.iloc[0]), "pr_auc": float(r["PR-AUC"]), "recall": float(r["recall"]),
               "precision": float(r["precision"])} for _, r in noise.iterrows()]

info = {
    "threshold": final["threshold_rf"],
    "attention_level": 0.15,
    "train_rows": final["train_rows"], "test_rows": final["test_rows"],
    "failure_rate_train": float(train.failure.mean()),
    "models": {k: {m: float(tr.loc[k, m]) for m in ["roc_auc", "pr_auc", "precision", "recall", "f1"]} |
                  {c: int(tr.loc[k, c]) for c in ["TN", "FP", "FN", "TP"]} for k in tr.index},
    "ci95": final["ci95"],
    "importance": [{"feature": a, "value": float(b)} for a, b in zip(imp["признак"], imp["падение PR-AUC"])],
    "noise": noise_list,
    "limits": limits,
    "ranges": ranges,
    "presets": presets,
}
json.dump(info, open(os.path.join(DEP, "model_info.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
print("Порог:", info["threshold"], "| ограничения:", limits)
print("Примеры:", json.dumps(presets, ensure_ascii=False))

# ---------------------------------------------------------------- иконки приложения
def make_icon(size, maskable=False):
    s = size * 4
    img = Image.new("RGBA", (s, s), (15, 23, 42, 255))
    d = ImageDraw.Draw(img)
    if not maskable:
        m = Image.new("L", (s, s), 0)
        ImageDraw.Draw(m).rounded_rectangle([0, 0, s, s], radius=int(s * 0.22), fill=255)
        img.putalpha(m)
    cx = cy = s / 2
    R = s * (0.24 if maskable else 0.30)
    teeth = 8
    pts = []
    for i in range(teeth * 4):
        ang = 2 * math.pi * i / (teeth * 4)
        r = R * 1.28 if (i % 4) in (0, 1) else R
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    d.polygon(pts, fill=(56, 189, 248, 255))
    d.ellipse([cx - R * 0.95, cy - R * 0.95, cx + R * 0.95, cy + R * 0.95], fill=(56, 189, 248, 255))
    d.ellipse([cx - R * 0.45, cy - R * 0.45, cx + R * 0.45, cy + R * 0.45], fill=(15, 23, 42, 255))
    w = R * 0.30
    d.line([(cx - w * 1.6, cy), (cx - w * 0.6, cy), (cx - w * 0.2, cy - w), (cx + w * 0.3, cy + w),
            (cx + w * 0.7, cy), (cx + w * 1.6, cy)], fill=(56, 189, 248, 255), width=int(s * 0.018), joint="curve")
    return img.resize((size, size), Image.LANCZOS)

for sz in (192, 512):
    make_icon(sz).save(os.path.join(DEP, "static", "icons", f"icon-{sz}.png"))
make_icon(512, maskable=True).save(os.path.join(DEP, "static", "icons", "icon-maskable-512.png"))
print("Иконки готовы.")

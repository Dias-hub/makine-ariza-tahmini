"""Запускает весь конвейер обучения по порядку: 01 -> 02 -> 03 -> 04.
Tüm eğitim hattını sırayla çalıştırır. Kullanım / Kullanım:  python run_all.py
Результаты пишутся в папку output/ (рядом со скриптами). Файлы приложения (main.py, static/ ...) НЕ затрагиваются.
"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STEPS = ["01_split_eda.py", "02_modeling.py", "03_results.py", "04_build_deploy.py"]

for step in STEPS:
    print(f"\n=== {step} ===", flush=True)
    t0 = time.time()
    subprocess.run([sys.executable, os.path.join(HERE, step)], cwd=HERE, check=True)
    print(f"[{step}] готово за {time.time() - t0:.0f} c", flush=True)

print("\nВсе этапы выполнены. Результаты: output/results, output/figures, output/models")

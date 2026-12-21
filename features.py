"""
Общий модуль признаков. Его импортируют и обучающий скрипт, и будущий сервер (API),
чтобы обучение и предсказание считали признаки ОДИНАКОВО.
"""
import numpy as np

BASE_NUM = ["air_temp_K", "process_temp_K", "rpm", "torque_Nm", "tool_wear_min"]   # исходные числовые признаки
NEW_NUM = ["temp_diff_K", "power_W", "wear_torque"]                                  # признаки, которые считаем сами
NUM_ALL = BASE_NUM + NEW_NUM
CAT_COLS = ["type"]                                                                  # L / M / H


def add_features(X):
    """Добавляет три физически осмысленных признака (считаются только из входных данных, утечки нет)."""
    X = X.copy()
    X["temp_diff_K"] = X["process_temp_K"] - X["air_temp_K"]                  # перепад температур (отвод тепла)
    X["power_W"] = X["torque_Nm"] * X["rpm"] * 2 * np.pi / 60                 # мощность = момент * угловая скорость
    X["wear_torque"] = X["tool_wear_min"] * X["torque_Nm"]                    # износ * момент (перегрузка)
    return X

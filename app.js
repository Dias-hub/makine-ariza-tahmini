/* Makine Arıza Tahmini: мобильное веб-приложение (PWA).
   Логика: форма -> запрос на сервер (REST API) -> результат. */
"use strict";

// ============ Данные автора (ЗАМЕНИ на свои) ============
const AUTHOR = { name: "Dias Shalgez", no: "210706060", course: "BİLM-321" };

// ============ Тексты: турецкий (tr) и русский (ru) ============
const T = {
  tr: {
    app_title: "Arıza Tahmini", app_sub: "Makine sensör verilerinden risk tahmini",
    srv_ready: "Sunucu hazır", srv_wake: "Sunucu uyanıyor…", srv_off: "Sunucuya ulaşılamıyor",
    nav_predict: "Tahmin", nav_model: "Model", nav_about: "Hakkında",
    form_title: "Makine verilerini girin", form_sub: "Sensör değerlerinden arıza riski hesaplanır.",
    presets_title: "Hızlı örnekler (test verisinden):",
    p_normal: "Normal çalışma", p_wear: "Aşınmış takım", p_torque: "Yüksek tork",
    f_type: "Ürün kalite tipi", h_type: "L: düşük, M: orta, H: yüksek kalite",
    f_air: "Hava sıcaklığı", f_proc: "Proses sıcaklığı", f_rpm: "Dönme hızı", f_torque: "Tork", f_wear: "Takım aşınması",
    hint_range: "Eğitim verisinde tipik aralık: {min}–{max}",
    btn_predict: "Riski hesapla", btn_clear: "Temizle",
    err_required: "Bu alan zorunludur.", err_num: "Geçerli bir sayı girin.", err_range: "{min} ile {max} arasında bir değer girin.",
    warn_title: "Dikkat: değerler eğitim aralığının dışında",
    warn_line: "{field}: {value} (eğitimde {min}–{max}). Tahmin güvenilir olmayabilir.",
    res_normal: "Normal çalışma", res_attention: "Dikkat", res_risk: "Arıza riski yüksek",
    res_normal_t: "Arıza riski düşük. Rutin izleme yeterli.",
    res_attention_t: "Risk karar eşiğinin altında ama yükselmiş. Makineyi yakından izleyin.",
    res_risk_t: "Arıza riski karar eşiğini aştı. Bakım kontrolü önerilir.",
    res_prob: "Arıza olasılığı", res_thr: "Karar eşiği", res_derived: "Hesaplanan değerler",
    d_temp: "Sıcaklık farkı", d_power: "Güç",
    loading: "Yükleniyor…", calc: "Hesaplanıyor…",
    net_err: "Sunucuya ulaşılamadı. Sunucu uyanıyor olabilir (en fazla 1 dakika sürebilir). Tekrar deneyin.",
    offline: "İnternet bağlantısı yok. Tahmin için çevrimiçi olmalısınız.",
    srv_err: "Sunucu hatası: {msg}", retry: "Tekrar dene",
    disclaimer: "Bu sonuç karar destek amaçlıdır; uzman bakım kararının yerini tutmaz.",
    m_title: "Model performansı (test)", m_sub: "Random Forest · {n} test kaydı · {k} arıza",
    m_prauc: "PR-AUC", m_recall: "Recall (bulunan arıza)", m_prec: "Precision (doğru alarm)", m_f1: "F1",
    ci_note: "%95 güven aralığı: Recall {a}–{b}, Precision {c}–{d}",
    cm_title: "Karışıklık matrisi", cm_pred_no: "Tahmin: Normal", cm_pred_yes: "Tahmin: Arıza",
    cm_real_no: "Gerçek: Normal", cm_real_yes: "Gerçek: Arıza",
    cmp_title: "Modellerin karşılaştırması", cmp_model: "Model",
    imp_title: "Hangi özellikler önemli?", imp_note: "Permütasyon önemi (testte PR-AUC düşüşü)",
    noise_title: "Sensör gürültüsüne dayanıklılık", noise_row: "Gürültü %{x}",
    a_title: "Proje hakkında",
    a_goal_h: "Amaç", a_goal: "Makine sensör verilerinden (sıcaklık, devir, tork, takım aşınması) arıza riskini tahmin eden bir karar destek aracı.",
    a_data_h: "Veri", a_data: "AI4I 2020 Predictive Maintenance: 10.000 sentetik kayıt, arıza oranı %{rate}. Eğitim: {tr} kayıt, test: {te} kayıt.",
    a_src: "Kaynak: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. Lisans: CC BY-NC-SA 4.0 (Kaggle sayfasında belirtilen).",
    a_model_h: "Model", a_model: "Pipeline (özellik üretimi + ölçekleme + kodlama) ve Random Forest. Karar eşiği {thr}: eğitim verisinde F1 değerini en yükseğe çıkaran eşik. Seviyeler: Normal < {att}; Dikkat {att}–{thr}; Arıza riski ≥ {thr}.",
    a_lim_h: "Sınırlılıklar",
    lim1: "Sensör gürültüsü: %10 gürültüde PR-AUC {a} → {b}.",
    lim2: "Devir 1400–1800 aralığında {f}/{n} arıza bulundu (recall {r}).",
    lim3: "Takım aşınması 200 dakikanın üstünde {f}/{n} arıza bulundu (recall {r}).",
    lim4: "Veri sentetiktir; gerçek makinelerde doğrulanmamıştır.",
    a_not_h: "Kullanılmaması gereken durumlar", a_not: "Güvenlik açısından kritik kararlar; eğitim aralığı dışındaki değerler; farklı makine türleri.",
    a_author: "Hazırlayan"
  },
  ru: {
    app_title: "Прогноз отказа", app_sub: "Оценка риска по данным датчиков станка",
    srv_ready: "Сервер готов", srv_wake: "Сервер просыпается…", srv_off: "Нет связи с сервером",
    nav_predict: "Прогноз", nav_model: "Модель", nav_about: "О проекте",
    form_title: "Введите данные станка", form_sub: "По показаниям датчиков считается риск отказа.",
    presets_title: "Быстрые примеры (из тестовых данных):",
    p_normal: "Нормальная работа", p_wear: "Изношенный инструмент", p_torque: "Высокий момент",
    f_type: "Тип качества изделия", h_type: "L: низкое, M: среднее, H: высокое качество",
    f_air: "Температура воздуха", f_proc: "Температура процесса", f_rpm: "Скорость вращения", f_torque: "Крутящий момент", f_wear: "Износ инструмента",
    hint_range: "Диапазон в обучающих данных: {min}–{max}",
    btn_predict: "Рассчитать риск", btn_clear: "Очистить",
    err_required: "Поле обязательно.", err_num: "Введите число.", err_range: "Введите значение от {min} до {max}.",
    warn_title: "Внимание: значения вне диапазона обучения",
    warn_line: "{field}: {value} (в обучении {min}–{max}). Прогноз может быть ненадёжным.",
    res_normal: "Нормальная работа", res_attention: "Внимание", res_risk: "Высокий риск отказа",
    res_normal_t: "Риск отказа низкий. Достаточно обычного наблюдения.",
    res_attention_t: "Риск ниже порога, но повышен. Наблюдайте за станком внимательнее.",
    res_risk_t: "Риск превысил порог решения. Рекомендуется проверка и обслуживание.",
    res_prob: "Вероятность отказа", res_thr: "Порог решения", res_derived: "Рассчитанные величины",
    d_temp: "Перепад температур", d_power: "Мощность",
    loading: "Загрузка…", calc: "Считаем…",
    net_err: "Нет связи с сервером. Возможно, он просыпается (до 1 минуты). Повторите.",
    offline: "Нет интернета. Для прогноза нужно подключение.",
    srv_err: "Ошибка сервера: {msg}", retry: "Повторить",
    disclaimer: "Результат носит вспомогательный характер и не заменяет решения специалиста по обслуживанию.",
    m_title: "Качество модели (тест)", m_sub: "Random Forest · {n} тестовых записей · {k} отказов",
    m_prauc: "PR-AUC", m_recall: "Recall (найдено отказов)", m_prec: "Precision (верные тревоги)", m_f1: "F1",
    ci_note: "95% доверительный интервал: Recall {a}–{b}, Precision {c}–{d}",
    cm_title: "Матрица ошибок", cm_pred_no: "Прогноз: норма", cm_pred_yes: "Прогноз: отказ",
    cm_real_no: "Факт: норма", cm_real_yes: "Факт: отказ",
    cmp_title: "Сравнение моделей", cmp_model: "Модель",
    imp_title: "Какие признаки важны?", imp_note: "Permutation importance (падение PR-AUC на тесте)",
    noise_title: "Устойчивость к шуму датчиков", noise_row: "Шум {x}%",
    a_title: "О проекте",
    a_goal_h: "Цель", a_goal: "Инструмент поддержки решений: оценивает риск отказа станка по данным датчиков (температура, обороты, момент, износ инструмента).",
    a_data_h: "Данные", a_data: "AI4I 2020 Predictive Maintenance: 10 000 синтетических записей, доля отказов {rate}%. Обучение: {tr} записей, тест: {te} записей.",
    a_src: "Источник: Matzka, S. (2020). AI4I 2020 Predictive Maintenance Dataset. UCI Machine Learning Repository. Лицензия: CC BY-NC-SA 4.0 (по странице Kaggle).",
    a_model_h: "Модель", a_model: "Pipeline (признаки + масштабирование + кодирование) и Random Forest. Порог решения {thr}: значение, дающее максимум F1 на обучающих данных. Уровни: Норма < {att}; Внимание {att}–{thr}; Риск отказа ≥ {thr}.",
    a_lim_h: "Ограничения",
    lim1: "Шум датчиков: при шуме 10% PR-AUC падает {a} → {b}.",
    lim2: "При оборотах 1400–1800 найдено {f} из {n} отказов (recall {r}).",
    lim3: "При износе инструмента более 200 минут найдено {f} из {n} отказов (recall {r}).",
    lim4: "Данные синтетические; на реальных станках не проверялись.",
    a_not_h: "Когда нельзя использовать", a_not: "Критичные для безопасности решения; значения вне диапазона обучения; другие типы станков.",
    a_author: "Автор"
  }
};

let lang = "tr";
try { lang = localStorage.getItem("lang") || "tr"; } catch (e) { /* хранилище недоступно */ }
let INFO = null;

const $ = (s, r = document) => r.querySelector(s);
const $$ = (s, r = document) => Array.from(r.querySelectorAll(s));
const t = (k, vars = {}) => (T[lang][k] ?? k).replace(/\{(\w+)\}/g, (_, v) => (vars[v] ?? ""));
const locale = () => (lang === "tr" ? "tr-TR" : "ru-RU");
const fmt = (x, d = 2) => Number(x).toLocaleString(locale(), { minimumFractionDigits: d, maximumFractionDigits: d });
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

// ============ Поля формы ============
const FIELDS = [
  { id: "air_temp_K", label: "f_air", unit: "K", step: "0.1", hard: [280, 320] },
  { id: "process_temp_K", label: "f_proc", unit: "K", step: "0.1", hard: [290, 330] },
  { id: "rpm", label: "f_rpm", unit: "rpm", step: "1", hard: [500, 5000] },
  { id: "torque_Nm", label: "f_torque", unit: "Nm", step: "0.1", hard: [0, 150] },
  { id: "tool_wear_min", label: "f_wear", unit: "min", step: "1", hard: [0, 400] }
];

function buildFields() {
  $("#fields").innerHTML = FIELDS.map((f) => `
    <div class="field" data-f="${f.id}">
      <label for="${f.id}"><span data-i="${f.label}"></span> <em>[${f.unit}]</em></label>
      <input id="${f.id}" name="${f.id}" type="number" inputmode="decimal" step="${f.step}" autocomplete="off">
      <small class="hint"></small>
      <small class="err" role="alert"></small>
    </div>`).join("");
}

function applyLang() {
  document.documentElement.lang = lang;
  $$("[data-i]").forEach((el) => { el.textContent = t(el.dataset.i); });
  $("#langBtn").textContent = lang.toUpperCase();
  updateHints();
  setServer(serverState);
  if (INFO) { renderModel(); renderAbout(); }
  const r = $("#result"); if (r.dataset.last) { r.innerHTML = ""; delete r.dataset.last; }
}

function updateHints() {
  FIELDS.forEach((f) => {
    const h = $(`[data-f="${f.id}"] .hint`);
    if (INFO && INFO.ranges[f.id]) {
      const r = INFO.ranges[f.id], d = f.step === "1" ? 0 : 1;
      h.textContent = t("hint_range", { min: fmt(r.min, d), max: fmt(r.max, d) });
    } else { h.textContent = ""; }
  });
}

// ============ Статус сервера ============
let serverState = "wait";
function setServer(state) {
  serverState = state;
  const chip = $("#srv");
  chip.className = "chip " + (state === "ok" ? "ok" : state === "off" ? "off" : "wait");
  chip.textContent = t(state === "ok" ? "srv_ready" : state === "off" ? "srv_off" : "srv_wake");
}

async function pingServer(maxSeconds = 90) {
  const t0 = Date.now();
  setServer("wait");
  while ((Date.now() - t0) / 1000 < maxSeconds) {
    try {
      const ctl = new AbortController();
      const timer = setTimeout(() => ctl.abort(), 8000);
      const r = await fetch("/health", { signal: ctl.signal, cache: "no-store" });
      clearTimeout(timer);
      if (r.ok) { setServer("ok"); return true; }
    } catch (e) { /* пробуем снова */ }
    await new Promise((res) => setTimeout(res, 3000));
  }
  setServer("off");
  return false;
}

async function loadInfo() {
  if (INFO) return;
  for (let i = 0; i < 3 && !INFO; i++) {
    try {
      const r = await fetch("/api/info", { cache: "no-store" });
      if (r.ok) INFO = await r.json();
    } catch (e) { await new Promise((res) => setTimeout(res, 2000)); }
  }
  if (INFO) { updateHints(); renderModel(); renderAbout(); }
}

// ============ Валидация и отправка ============
function readForm() {
  const data = { type: $('input[name="type"]:checked').value };
  let ok = true;
  FIELDS.forEach((f) => {
    const wrap = $(`[data-f="${f.id}"]`), err = $(".err", wrap), raw = $("#" + f.id).value.trim().replace(",", ".");
    let msg = "";
    if (raw === "") msg = t("err_required");
    else if (!isFinite(Number(raw))) msg = t("err_num");
    else if (Number(raw) < f.hard[0] || Number(raw) > f.hard[1]) msg = t("err_range", { min: f.hard[0], max: f.hard[1] });
    wrap.classList.toggle("bad", !!msg);
    err.textContent = msg;
    if (msg) ok = false; else data[f.id] = Number(raw);
  });
  return ok ? data : null;
}

function fieldName(id) { const f = FIELDS.find((x) => x.id === id); return f ? t(f.label) : id; }

function renderResult(res) {
  const lv = res.level, pct = res.probability * 100, thr = res.threshold * 100;
  const warn = res.warnings.length ? `
    <div class="warnbox"><b>${esc(t("warn_title"))}</b>${res.warnings.map((w) =>
      `<div>• ${esc(t("warn_line", { field: fieldName(w.field), value: fmt(w.value, 1), min: fmt(w.min, 1), max: fmt(w.max, 1) }))}</div>`).join("")}</div>` : "";
  $("#result").innerHTML = `
    <div class="res ${lv}">
      <p class="title">${esc(t("res_" + lv))}</p>
      <p class="big">${fmt(pct, 1)}<small> %</small></p>
      <div class="barlab"><span>${esc(t("res_prob"))}</span><span>${esc(t("res_thr"))}: ${fmt(thr, 1)} %</span></div>
      <div class="bar"><div class="fill" style="width:${Math.min(100, pct)}%"></div><div class="mark" style="left:${Math.min(100, thr)}%"></div></div>
      <p>${esc(t("res_" + lv + "_t"))}</p>
      <h3 style="margin:12px 0 4px;font-size:14px">${esc(t("res_derived"))}</h3>
      <div class="kv"><span>${esc(t("d_temp"))}</span><b>${fmt(res.derived.temp_diff_K, 1)} K</b></div>
      <div class="kv"><span>${esc(t("d_power"))}</span><b>${fmt(res.derived.power_W / 1000, 2)} kW</b></div>
      ${warn}
      <p class="disc">${esc(t("disclaimer"))}</p>
    </div>`;
  $("#result").dataset.last = "1";
  $("#result").scrollIntoView({ behavior: "smooth", block: "start" });
}

function renderError(text) {
  $("#result").innerHTML = `<div class="errbox"><b>${esc(text)}</b><div><button type="button" class="btn primary" id="retryBtn">${esc(t("retry"))}</button></div></div>`;
  $("#result").dataset.last = "";
  $("#retryBtn").addEventListener("click", () => $("#form").requestSubmit());
}

async function onSubmit(ev) {
  ev.preventDefault();
  const data = readForm();
  if (!data) { const bad = $(".field.bad input"); if (bad) bad.focus(); return; }
  if (navigator.onLine === false) { renderError(t("offline")); return; }
  const btn = $("#btnPredict");
  btn.disabled = true; btn.innerHTML = `<span class="spin"></span>${esc(t("calc"))}`;
  try {
    const ctl = new AbortController();
    const timer = setTimeout(() => ctl.abort(), 75000);   // бесплатный сервер может «просыпаться» до минуты
    const r = await fetch("/api/predict", { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(data), signal: ctl.signal });
    clearTimeout(timer);
    if (r.ok) { setServer("ok"); renderResult(await r.json()); }
    else {
      let msg = "HTTP " + r.status;
      try { const j = await r.json(); if (Array.isArray(j.detail) && j.detail[0]) msg = `${j.detail[0].loc.slice(-1)[0]}: ${j.detail[0].msg}`; else if (j.detail) msg = String(j.detail); } catch (e) { /* ignore */ }
      renderError(t("srv_err", { msg }));
    }
  } catch (e) {
    setServer("off"); renderError(t("net_err")); pingServer(90);
  } finally {
    btn.disabled = false; btn.textContent = t("btn_predict");
  }
}

function applyPreset(name) {
  if (!INFO || !INFO.presets[name]) return;
  const p = INFO.presets[name];
  $(`input[name="type"][value="${p.type}"]`).checked = true;
  FIELDS.forEach((f) => { $("#" + f.id).value = p[f.id]; });
  $$(".field.bad").forEach((el) => el.classList.remove("bad"));
  $$(".err").forEach((el) => { el.textContent = ""; });
}

function clearForm() {
  $("#form").reset();
  $$(".field.bad").forEach((el) => el.classList.remove("bad"));
  $$(".err").forEach((el) => { el.textContent = ""; });
  $("#result").innerHTML = ""; $("#result").dataset.last = "";
}

// ============ Экран «Модель» ============
function renderModel() {
  const rf = INFO.models.RandomForest, ci = INFO.ci95;
  const nFail = rf.TP + rf.FN;
  const names = { Dummy: "Dummy", LogisticRegression: "Logistic Regression", RandomForest: "Random Forest" };
  const rows = ["Dummy", "LogisticRegression", "RandomForest"].map((k) => {
    const m = INFO.models[k];
    return `<tr class="${k === "RandomForest" ? "best" : ""}"><td>${names[k]}</td><td>${fmt(m.pr_auc, 3)}</td><td>${fmt(m.recall, 2)}</td><td>${fmt(m.precision, 2)}</td><td>${fmt(m.f1, 2)}</td></tr>`;
  }).join("");
  const maxImp = Math.max(...INFO.importance.map((x) => x.value));
  const map = { air_temp_K: "f_air", process_temp_K: "f_proc", rpm: "f_rpm", torque_Nm: "f_torque", tool_wear_min: "f_wear", type: "f_type" };
  const imp = INFO.importance.map((x) =>
    `<div class="imp"><span class="n">${esc(t(map[x.feature] || x.feature))}</span><span class="b"><i style="width:${(x.value / maxImp) * 100}%"></i></span><span class="v">${fmt(x.value, 2)}</span></div>`).join("");
  const noise = INFO.noise.map((r) => `<tr><td>${esc(t("noise_row", { x: fmt(r.noise * 100, 0) }))}</td><td>${fmt(r.pr_auc, 3)}</td><td>${fmt(r.recall, 2)}</td></tr>`).join("");
  $("#modelBody").innerHTML = `
    <div class="card">
      <h2>${esc(t("m_title"))}</h2>
      <p class="muted small">${esc(t("m_sub", { n: INFO.test_rows, k: nFail }))}</p>
      <div class="grid4">
        <div class="metric"><b>${fmt(rf.pr_auc, 3)}</b><span>${esc(t("m_prauc"))}</span></div>
        <div class="metric"><b>${fmt(rf.recall, 2)}</b><span>${esc(t("m_recall"))}</span></div>
        <div class="metric"><b>${fmt(rf.precision, 2)}</b><span>${esc(t("m_prec"))}</span></div>
        <div class="metric"><b>${fmt(rf.f1, 2)}</b><span>${esc(t("m_f1"))}</span></div>
      </div>
      <p class="muted small">${esc(t("ci_note", { a: fmt(ci.recall[0], 2), b: fmt(ci.recall[1], 2), c: fmt(ci.precision[0], 2), d: fmt(ci.precision[1], 2) }))}</p>
    </div>
    <div class="card">
      <h2>${esc(t("cm_title"))}</h2>
      <div class="cm">
        <span></span><span class="h">${esc(t("cm_pred_no"))}</span><span class="h">${esc(t("cm_pred_yes"))}</span>
        <span class="h">${esc(t("cm_real_no"))}</span><div class="c good">${rf.TN}<small>TN</small></div><div class="c badc">${rf.FP}<small>FP</small></div>
        <span class="h">${esc(t("cm_real_yes"))}</span><div class="c badc">${rf.FN}<small>FN</small></div><div class="c good">${rf.TP}<small>TP</small></div>
      </div>
    </div>
    <div class="card">
      <h2>${esc(t("cmp_title"))}</h2>
      <table class="t"><tr><th>${esc(t("cmp_model"))}</th><th>PR-AUC</th><th>Recall</th><th>Prec.</th><th>F1</th></tr>${rows}</table>
    </div>
    <div class="card">
      <h2>${esc(t("imp_title"))}</h2>
      <p class="muted small">${esc(t("imp_note"))}</p>${imp}
    </div>
    <div class="card">
      <h2>${esc(t("noise_title"))}</h2>
      <table class="t"><tr><th></th><th>PR-AUC</th><th>Recall</th></tr>${noise}</table>
    </div>`;
}

// ============ Экран «О проекте» (model card) ============
function renderAbout() {
  const L = INFO.limits;
  const n0 = INFO.noise.find((x) => x.noise === 0), n1 = INFO.noise.find((x) => Math.abs(x.noise - 0.1) < 1e-9);
  $("#aboutBody").innerHTML = `
    <div class="card">
      <h2>${esc(t("a_title"))}</h2>
      <h3>${esc(t("a_goal_h"))}</h3><p>${esc(t("a_goal"))}</p>
      <h3>${esc(t("a_data_h"))}</h3>
      <p>${esc(t("a_data", { rate: fmt(INFO.failure_rate_train * 100, 1), tr: INFO.train_rows, te: INFO.test_rows }))}</p>
      <p class="muted small">${esc(t("a_src"))}</p>
      <h3>${esc(t("a_model_h"))}</h3>
      <p>${esc(t("a_model", { thr: fmt(INFO.threshold, 3), att: fmt(INFO.attention_level, 2) }))}</p>
      <h3>${esc(t("a_lim_h"))}</h3>
      <ul class="l">
        <li>${esc(t("lim1", { a: fmt(n0.pr_auc, 3), b: fmt(n1.pr_auc, 3) }))}</li>
        <li>${esc(t("lim2", { f: L.rpm_mid.found, n: L.rpm_mid.failures, r: fmt(L.rpm_mid.recall, 2) }))}</li>
        <li>${esc(t("lim3", { f: L.wear_high.found, n: L.wear_high.failures, r: fmt(L.wear_high.recall, 2) }))}</li>
        <li>${esc(t("lim4"))}</li>
      </ul>
      <h3>${esc(t("a_not_h"))}</h3><p>${esc(t("a_not"))}</p>
      <p class="disc">${esc(t("disclaimer"))}</p>
      <h3>${esc(t("a_author"))}</h3>
      <p>${esc(AUTHOR.name)} · ${esc(AUTHOR.no)} · ${esc(AUTHOR.course)}</p>
    </div>`;
}

// ============ Запуск ============
function switchTab(name) {
  $$(".tab").forEach((el) => el.classList.toggle("active", el.id === "tab-" + name));
  $$(".nav").forEach((el) => el.classList.toggle("active", el.dataset.tab === name));
  window.scrollTo({ top: 0 });
}

function init() {
  buildFields();
  applyLang();
  $("#form").addEventListener("submit", onSubmit);
  $("#btnClear").addEventListener("click", clearForm);
  $$("[data-preset]").forEach((b) => b.addEventListener("click", () => applyPreset(b.dataset.preset)));
  $$(".nav").forEach((b) => b.addEventListener("click", () => switchTab(b.dataset.tab)));
  $("#langBtn").addEventListener("click", () => {
    lang = lang === "tr" ? "ru" : "tr";
    try { localStorage.setItem("lang", lang); } catch (e) { /* ignore */ }
    applyLang();
  });
  pingServer(90).then((up) => { if (up) loadInfo(); });
  loadInfo();
  if ("serviceWorker" in navigator) navigator.serviceWorker.register("/sw.js").catch(() => { /* не критично */ });
}

document.addEventListener("DOMContentLoaded", init);

// Тексты и разметка. Принимает ответ POST /api/v1/predict/cell как есть.
import { LEVELS, THRESHOLDS, levelOf, pct, reported } from './scene.js';
export const num = (v, d = 1) => v.toLocaleString('ru-RU', { minimumFractionDigits: d, maximumFractionDigits: d }).replace('-', '−');
export const plural = (n, a, b, c) => { const d = n % 10, h = n % 100; return d === 1 && h !== 11 ? a : d > 1 && d < 5 && (h < 12 || h > 14) ? b : c; };
export const oblast = (r) => (/бласть/.test(r) ? r : /ая$/.test(r) ? r + ' область' : 'Область ' + r);
const esc = (s) => String(s).replace(/[&<>"']/g, (c) => '&#' + c.charCodeAt(0) + ';');
const FREQ = ['Меньше 1 из 100', 'Примерно 7 из 100', 'Примерно 25 из 100', 'От 42 до 50 из 100'];
const LAND = { lc_grass: ['Степь', '#C9A24B'], lc_crop: ['Пашня', '#F0DFA0'], lc_tree: ['Лес', '#4FA36A'], lc_shrub: ['Кустарник', '#8E8B4E'], lc_built: ['Застройка', '#D8D5CE'], lc_water: ['Вода', '#4AA3C4'], lc_bare: ['Пустыня', '#A9774F'] };
// имя колонки: подпись, единица, знаков после запятой, множитель
export const FEATURES = {
  temp_max: ['Макс. температура', '°C', 0, 1], temp_7d_mean: ['Средняя температура за 7 дней', '°C', 0, 1], humidity_min: ['Мин. влажность', '%', 0, 1], wind_max: ['Макс. ветер', 'км/ч', 0, 1], precip_7d: ['Осадки за 7 дней', 'мм', 1, 1], precip_30d: ['Осадки за 30 дней', 'мм', 0, 1], days_without_rain: ['Без дождя', 'дн.', 0, 1], soil_moisture: ['Влажность почвы', 'м³/м³', 2, 1],
  lc_grass: ['Доля степи', '%', 0, 100], lc_crop: ['Доля пашни', '%', 0, 100], lc_tree: ['Доля леса', '%', 0, 100], lc_shrub: ['Доля кустарника', '%', 0, 100], lc_built: ['Доля застройки', '%', 0, 100], lc_water: ['Доля воды', '%', 0, 100], lc_bare: ['Доля пустыни', '%', 0, 100],
  ndvi_mean: ['Растительность, NDVI', '', 2, 1], ndvi_max: ['Пик растительности, NDVI', '', 2, 1], evi_mean: ['Растительность, EVI', '', 2, 1], elev_mean: ['Высота', 'м', 0, 1], slope_mean: ['Уклон', '°', 1, 1], dist_built_km: ['До посёлка', 'км', 0, 1], dist_water_km: ['До воды', 'км', 0, 1],
  month: ['Месяц', '', 0, 1], day_of_year: ['День года', '', 0, 1], temp_mean: ['Средняя температура', '°C', 0, 1], humidity_mean: ['Средняя влажность', '%', 0, 1], humidity_7d_mean: ['Влажность за 7 дней', '%', 0, 1], precip_sum: ['Осадки за день', 'мм', 1, 1], precip_14d: ['Осадки за 14 дней', 'мм', 0, 1],
};
const feat = (f) => { const [n, u, d, k] = FEATURES[f.feature] || [esc(f.feature), '', 2, 1]; return `${n} ${num(f.value * k, d)}${u ? ' ' + u : ''}`; };
const offSeason = (date) => { const m = +String(date).slice(5, 7); return m < 3 || m > 10; };
export function cellHTML(d) {
  const p = d.probability, l = levelOf(p), M = Math.max(0.65, THRESHOLDS[2] * 1.25), E = [0, ...THRESHOLDS, M], w = d.weather_summary, t = d.terrain_summary, mx = Math.max(0.6, ...d.top_factors.map((f) => Math.abs(f.contribution)));
  const land = Object.keys(LAND).map((k) => [t[k] || 0, ...LAND[k]]).filter((q) => q[0] > 0.015).sort((a, b) => b[0] - a[0]), wx = (a) => `<div class="wx">${a.map((q) => `<p><b>${q[0]}<small> ${q[1]}</small></b>${q[2]}</p>`).join('')}</div>`;
  return `<div><h2>${esc(oblast(d.region))}</h2><p class="id">Ячейка ${esc(d.cell_id)}, около 40 × 55 км</p><div class="pr" style="--c:${LEVELS[l].color}"><b>${num(p * 100)}<small> %</small></b><span>${LEVELS[l].ru}</span></div>
<div class="sc">${LEVELS.map((v, i) => `<i class="${i === l ? 'on' : ''}" style="--c:${v.color};flex:${(E[i + 1] - E[i]) * 100}"></i>`).join('')}<em style="left:${Math.min(98, (p / M) * 100)}%"></em>${THRESHOLDS.map((q) => `<span style="left:${(q / M) * 100}%">${num(q * 100)}</span>`).join('')}</div>
<p class="say">${offSeason(d.date) ? '<b>Вне сезона.</b> Модель не обучалась на этих месяцах, число только для справки.' : reported() ? `<b>${FREQ[l]}</b> таких ячеек действительно горят в следующие 3 дня.` : ''}${d.actual_fire == null ? '' : d.actual_fire ? '<span class="f">Здесь был реальный пожар, NASA FIRMS</span>' : ' Здесь пожара не было.'}</p></div>
<div><h3>Почему такой риск</h3><div class="sh">${d.top_factors.map((f) => { const v = f.contribution, q = (Math.abs(v) / mx) * 50; return `<div class="${v > 0 ? 'up' : 'dn'}"><span>${feat(f)}</span><span>${v > 0 ? '+' : '−'}${num(Math.abs(v), 2)}</span><u><i style="${v > 0 ? 'left' : 'right'}:50%;width:${q}%"></i></u></div>`; }).join('')}</div><p class="k2"><span>снижает</span><span>повышает</span></p></div>
<div><h3>Погода</h3>${wx([[num(w.temp_max, 0), '°C', 'макс. температура'], [num(w.humidity_min, 0), '%', 'мин. влажность'], [num(w.wind_max, 0), 'км/ч', 'макс. ветер'], [num(w.precip_7d), 'мм', 'осадки за 7 дней'], [num(w.days_without_rain, 0), 'дн.', 'без дождя'], [num(w.soil_moisture, 2), '', 'влажность почвы']])}</div>
<div><h3>Местность</h3><div class="ld">${land.map((q) => `<i style="flex:${q[0]};background:${q[2]}"></i>`).join('')}</div><div class="lk">${land.slice(0, 4).map((q) => `<span style="--c:${q[2]}">${q[1]} ${num(q[0] * 100, 0)} %</span>`).join('')}</div>${wx([[num(t.ndvi_mean, 2), '', 'NDVI'], [num(t.elev_mean, 0), 'м', 'высота'], [num(t.dist_built_km, 0), 'км', 'до посёлка']])}</div>`;
}
export function summary(p, fire, cells) {
  const n = [0, 0, 0, 0], by = {}; let mx = 0, f = 0, m = 0; p.forEach((v, i) => { const l = levelOf(v), r = (by[cells[i][2]] ??= [0, 0, 0]); n[l]++; r[0]++; r[1] += l > 1; r[2] += v; if (v > p[mx]) mx = i; if (fire?.[i]) { f++; m += l > 0; } });
  const [name, r] = Object.entries(by).sort((a, b) => b[1][1] - a[1][1] || b[1][2] / b[1][0] - a[1][2] / a[1][0])[0]; return { n, hi: n[2] + n[3], mx, name, r, f, m };
}
export { pct, esc };

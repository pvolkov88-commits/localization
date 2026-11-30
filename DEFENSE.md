# Шпаргалка к защите (30 мин)

Формат: 5 мин демо → 10 мин архитектура → 10 мин вопросы → 5 мин roadmap.

## Демо (5 мин)

```bash
uvicorn app.main:app --port 8000
python scripts/localize_example.py --all
```

Показать по порядку:

1. **case_01** — лёгкий: 500 м → 0.2 м, conf 0.96.
2. **case_03** — стресс-радиус: 5 км → 0.5 м на карте ~13×13 км.
3. **case_04** — кадр 2014 г. vs карта 2025–26: ещё находится (3.9 м), но conf 0.59, 21 inlier.
4. **case_05 / case_06** — failure modes: лес другой даты и город 2014 г. → **422**, без уверенного ложного fix.

Открыть `examples/case_*/visualization.png` (оранжевый prior → зелёный result).

Swagger: `http://127.0.0.1:8000/docs`.

## Архитектура (10 мин)

```
POST /localize
  → Georeferencer   GSD, zoom, центр поиска (+ сдвиг footprint по pitch/roll)
  → MapFetcher      Esri XYZ-тайлы, кэш, лимит 16×16 → понижение zoom
  → Localizer       nadir-warp → −yaw → resize к GSD карты
                    → coarse NCC → SIFT+RANSAC → lat/lon + confidence
```

Ключевые тезисы:

- **GSD** связывает высоту/FOV с zoom карты: `m/px = cos(lat)·156543/2^z`.
- При **pitch ≠ 0** центр кадра ≠ точка под БПЛА: сдвиг `h·tan(θ)`, кадр выпрямляется гомографией `H = K R⁻¹ K⁻¹` (плоская земля).
- **Coarse-to-fine**: корреляция сужает область, SIFT уточняет; при 5 км zoom вынужденно ниже планового.
- **422** — не «не нашли картинку», а «нашли, но ненадёжно»: мало inliers, плохой scale, низкий confidence, неоднозначность.

## Вопросы из ТЗ

### Как выбираете zoom при высоте и GSD?

Считаем GSD кадра: `2·h·tan(HFOV/2) / width_px`. Решаем
`cos(lat)·156543/2^z ≈ GSD`, округляем, clamp 12–20. Если bbox на этом zoom
> 16×16 тайлов — понижаем zoom, пока сетка не влезет. Поэтому case_01:
план 19 → факт 17; case_03: 16 → 14.

### Ошибка 5 км — что делать? Как масштабировать поиск?

Не матчить полный растр в максимальном разрешении. Сейчас: один fetch с
пониженным zoom + coarse NCC по всей карте + fine в ROI. Roadmap: place
recognition / NetVLAD на низком zoom → top-K → догрузка высокого zoom только
вокруг кандидатов (иначе OOM и ложные matches).

### Как оцениваете confidence? Когда отклоняете?

Эвристика 0…1: inliers, inlier ratio, residual, coarse score, штраф за
`ambiguity_ratio`. **Не вероятность.**

422 если: нет совпадения; scale вне [0.6, 1.7]; мало inliers; сильный
повторяющийся пик корреляции (≥ 0.7 и второй > 0.9 первого); вторая модель
RANSAC в другом месте; confidence < 0.25.

Порог 0.25 обоснован Monte Carlo (`examples/monte_carlo/`): без шума наклона
fake rate = 0 при любом пороге до 0.5; «fakes» в профиле `full` — это
`h·tan(σ_θ)`, а не ложные совпадения. Confidence ошибку углов не видит.

### Ночной thermal (Boson LWIR)?

Другой домен: RGB-satellite почти бесполезен. Меняется Localizer (edges /
cross-modal RGB↔LWIR) и, возможно, слой карты. Pipeline (геометрия → fetch →
match) тот же; интерфейс `Localizer` уже отдельный модуль.

### Pitch 15° — что ломается?

1. Центр кадра смещён на `h·tan 15°` (на 300 м ≈ 80 м) — Georeferencer это
   учитывает.
2. Перспектива ≠ ортофото — кадр warp'ится в надир; здания/рельеф всё равно
   смещаются (`r·H/h`).
3. После warp остаётся меньше полезной площади; на 100 м / 15° fine может
   упасть (pitch-roundtrip в MC использует 10°).

### Бортовой контур 10 Hz INS + 1 Hz camera?

Visual localization — редкий absolute update в EKF/UKF; между кадрами — INS.
`/localize` асинхронно (сейчас sync endpoint в threadpool FastAPI). Измерение
привязано к моменту съёмки (delayed update). В ковариацию ответа:
`σ² ≈ (σ_px·GSD)² + (h·σ_θ)²` — второй член из INS, не из картинки.

## Roadmap на 3 месяца (5 мин)

Связка с ограничениями README §b:

| Месяц | Что | Закрывает |
|---|---|---|
| 1 | SuperPoint+LightGlue как второй backend; place recognition + refine на 5 км | сезон/освещение, большой радиус |
| 2 | DEM / ray casting; ковариация вместо скаляра; ambiguity на «похожие кварталы» | pitch/рельеф, fake rate от углов |
| 3 | Fusion с INS (EKF); кейсы на UAV-VisLoc / Wayback; SIL в AirSim | бортовой контур, реальная точность |

Честно сказать: текущие case_01–03 — **closure test** (кадр и карта из одного
снимка). Реальная точность ограничена подложкой и геометрией, не выбором
SIFT vs SuperPoint.

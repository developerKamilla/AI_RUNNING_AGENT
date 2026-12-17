import math
import random
import json
import time

import numpy as np
from shapely.geometry import LineString

from route_ai.osm_router import load_graph, build_route, normalized_points_to_geo, SHAPE_HALF_SIZE_M
from route_ai.yandex_ai import ask_qwen_json

MAX_ROUTE_BUILDS = 14
DEFAULT_ATTEMPTS = 4
DEFAULT_REFINEMENT_ATTEMPTS = 2
DEFAULT_AI_ROUNDS = 1
SCORE_SAMPLE_COUNT = 60
CACHE_PRECISION = 4
LENGTH_DEVIATION_WEIGHT = 0.12
MIN_SCALE, MAX_SCALE = 0.6, 1.5
MIN_SHIFT, MAX_SHIFT = -0.25, 0.25
MIN_SIZE_FACTOR, MAX_SIZE_FACTOR = 0.5, 6.0
MIN_LAYERS, MAX_LAYERS = 1, 3


def transform_points(points, scale, angle, dx, dy):
    angle = math.radians(angle)
    c, s = math.cos(angle), math.sin(angle)
    result = []
    for x, y in points:
        x, y = (float(x) - 0.5) * scale, (float(y) - 0.5) * scale
        result.append([x*c - y*s + 0.5 + dx, x*s + y*c + 0.5 + dy])
    return result


def make_layers(points, layer_count, layer_scales):
    """Создаёт вложенные контуры относительно центра bounding box рисунка."""
    xs = [p[0] for p in points]
    ys = [p[1] for p in points]
    cx, cy = (min(xs)+max(xs))/2, (min(ys)+max(ys))/2
    scales = list(layer_scales[:layer_count])
    if len(scales) < layer_count:
        defaults = {1: [1.0], 2: [1.0, 0.55], 3: [1.0, 0.68, 0.36]}
        scales = defaults[layer_count]
    layers = []
    for factor in scales:
        layers.append([[cx + (x-cx)*factor, cy + (y-cy)*factor] for x, y in points])
    return layers


def to_local_coordinates(coordinates, center_lat, center_lon):
    return [((lon-center_lon)*111320*math.cos(math.radians(center_lat)), (lat-center_lat)*111320) for lon, lat in coordinates]


def sample_line(line, count=SCORE_SAMPLE_COUNT):
    if line.length <= 0:
        return []
    return [line.interpolate(i/(count-1), normalized=True) for i in range(count)]


def parameters_cache_key(parameters):
    """Создаёт хешируемый ключ, включая вложенный tuple layer_scales."""
    flattened = []

    def add_values(value):
        if isinstance(value, (list, tuple)):
            for item in value:
                add_values(item)
        else:
            flattened.append(round(float(value), CACHE_PRECISION))

    add_values(parameters)
    return tuple(flattened)


def calculate_turn_penalty(coordinates):
    penalties = []
    for i in range(1, len(coordinates)-1):
        ax, ay = coordinates[i][0]-coordinates[i-1][0], coordinates[i][1]-coordinates[i-1][1]
        bx, by = coordinates[i+1][0]-coordinates[i][0], coordinates[i+1][1]-coordinates[i][1]
        la, lb = math.hypot(ax, ay), math.hypot(bx, by)
        if la < 1 or lb < 1:
            continue
        cosine = max(-1.0, min(1.0, (ax*bx+ay*by)/(la*lb)))
        penalties.append(max(0.0, math.degrees(math.acos(cosine))-120.0))
    return float(np.mean(penalties)) if penalties else 0.0


def calculate_repeated_edge_penalty(coordinates):
    seen, repeated, total = set(), 0.0, 0.0
    for a, b in zip(coordinates, coordinates[1:]):
        aa, bb = (round(a[0], 2), round(a[1], 2)), (round(b[0], 2), round(b[1], 2))
        edge = (aa, bb)
        length = math.hypot(bb[0]-aa[0], bb[1]-aa[1])
        total += length
        if edge in seen or (bb, aa) in seen:
            repeated += length
        else:
            seen.add(edge)
    return repeated/total if total else 0.0


def calculate_score(target_layers, route, center_lat, center_lon, size_m, target_length_km):
    if len(route) < 3 or not target_layers:
        return float("inf")
    route_local = to_local_coordinates(route, center_lat, center_lon)
    route_line = LineString(route_local)
    if route_line.length <= 0:
        return float("inf")
    # Каждый слой должен оставаться похожим на исходную форму.
    layer_scores = []
    for points in target_layers:
        geo = normalized_points_to_geo(points, center_lat, center_lon, size_m)
        geo.append(geo[0])
        target_line = LineString(to_local_coordinates(geo, center_lat, center_lon))
        if target_line.length <= 0:
            continue
        target_samples = sample_line(target_line)
        route_samples = sample_line(route_line)
        a = np.mean([target_line.distance(p) for p in route_samples])
        b = np.mean([route_line.distance(p) for p in target_samples])
        tail = np.percentile([target_line.distance(p) for p in route_samples], 90)
        layer_scores.append((a+b)/2 + 0.5 * tail)
    if not layer_scores:
        return float("inf")
    # Сходство оценивается по среднему отклонению до всех контуров.
    shape_score = float(np.mean(layer_scores))
    actual_km = route_line.length/1000
    length_penalty = abs(actual_km-target_length_km)*1000*LENGTH_DEVIATION_WEIGHT
    turn_penalty = calculate_turn_penalty(route_local)*0.12
    repeated_penalty = calculate_repeated_edge_penalty(route_local)*450
    return float(shape_score + length_penalty + turn_penalty + repeated_penalty)


def get_contour_description(points):
    xs, ys = [float(p[0]) for p in points], [float(p[1]) for p in points]
    step = max(1, len(points)//24)
    return {
        "points_count": len(points),
        "width": round(max(xs)-min(xs), 4),
        "height": round(max(ys)-min(ys), 4),
        "aspect_ratio": round((max(xs)-min(xs))/(max(ys)-min(ys)), 4) if max(ys)>min(ys) else 0,
        "sample_points": [[round(float(x),4), round(float(y),4)] for x,y in points[::step][:24]],
    }


def normalize_parameters(data):
    try:
        scale, angle = float(data["scale"]), float(data["angle"])
        dx, dy = float(data["dx"]), float(data["dy"])
        size_factor = float(data.get("size_factor", 1.0))
        layer_count = int(data.get("layer_count", 1))
        raw_scales = data.get("layer_scales", [1.0, 0.55, 0.30])
        layer_scales = [float(v) for v in raw_scales]
    except (KeyError, TypeError, ValueError):
        return None
    values = [scale, angle, dx, dy, size_factor] + layer_scales
    if not all(math.isfinite(v) for v in values):
        return None
    layer_count = max(MIN_LAYERS, min(MAX_LAYERS, layer_count))
    defaults = {1:[1.0], 2:[1.0,0.55], 3:[1.0,0.68,0.36]}
    if len(layer_scales) < layer_count:
        layer_scales = defaults[layer_count]
    layer_scales = layer_scales[:layer_count]
    # Масштабы должны идти от внешнего к внутреннему.
    layer_scales[0] = 1.0
    for i in range(1, len(layer_scales)):
        layer_scales[i] = max(0.18, min(layer_scales[i-1]-0.05, layer_scales[i]))
    return (
        max(MIN_SCALE,min(MAX_SCALE,scale)),
        max(-180.0,min(180.0,angle)),
        max(MIN_SHIFT,min(MAX_SHIFT,dx)),
        max(MIN_SHIFT,min(MAX_SHIFT,dy)),
        max(MIN_SIZE_FACTOR,min(MAX_SIZE_FACTOR,size_factor)),
        layer_count,
        tuple(layer_scales),
    )


def params_to_dict(params):
    scale, angle, dx, dy, size_factor, layer_count, layer_scales = params
    return {"scale":scale,"angle":angle,"dx":dx,"dy":dy,"size_factor":size_factor,"layer_count":layer_count,"layer_scales":list(layer_scales)}


def ask_planner(points, target_length_km):
    system = """
Ты — AI-планировщик пешеходных маршрутов. Подбери геометрию маршрута по контуру и целевой длине.
Параметры: scale 0.6..1.5, angle -180..180, dx/dy -0.25..0.25, size_factor 0.5..6,
layer_count 1..3, layer_scales — вложенные масштабы от внешнего к внутреннему.
Для небольшого рисунка и большой длины допускай 2-3 слоя. Не выбирай много слоёв автоматически:
если одного слоя достаточно, используй один. Верни только JSON:
{"scale":1.0,"angle":0,"dx":0,"dy":0,"size_factor":1.0,"layer_count":2,"layer_scales":[1.0,0.55],"reason":"..."}
"""
    result = ask_qwen_json(system, json.dumps({"contour":get_contour_description(points),"target_length_km":target_length_km}, ensure_ascii=False))
    params = normalize_parameters(result)
    if params is None:
        raise ValueError("Планировщик вернул некорректные параметры.")
    return params, result.get("reason", "")


def ask_critic(points, history, best, round_number, target_length_km):
    top = sorted(history, key=lambda x:x["score"])[:8]
    history_data = [{k:round(v,3) if isinstance(v,float) else v for k,v in item.items() if k in ("score","actual_length_km","length_difference_km","size_factor","layer_count","scale","angle","dx","dy")} for item in top]
    system = """
Ты — AI-критик построения пешеходных маршрутов. Python строит реальные маршруты и считает score; меньше — лучше.
Главная цель — длина рядом с target_length_km при сохранении формы. Если длина мала, увеличивай size_factor
или добавляй слой. Если длина велика, уменьшай size_factor или число слоёв. Допустимо 1-3 слоя.
Параметры: scale 0.6..1.5, angle -180..180, dx/dy -0.25..0.25, size_factor 0.5..6.
Верни ровно 3 новых кандидата JSON:
{"candidates":[{"scale":1,"angle":0,"dx":0,"dy":0,"size_factor":1,"layer_count":2,"layer_scales":[1,0.55]}],"reason":"..."}
"""
    user = {"contour":get_contour_description(points),"round":round_number,"target_length_km":target_length_km,"best":{k:best[k] for k in ("scale","angle","dx","dy","size_factor","layer_count","layer_scales","actual_length_km","score")},"history":history_data}
    result = ask_qwen_json(system, json.dumps(user, ensure_ascii=False))
    candidates = result.get("candidates")
    if not isinstance(candidates,list):
        raise ValueError("Критик не вернул candidates.")
    valid = [p for item in candidates if isinstance(item,dict) and (p:=normalize_parameters(item)) is not None]
    if not valid:
        raise ValueError("Критик не предложил корректных вариантов.")
    return valid[:3], result.get("reason","")


def optimize_route(points, center_lat, center_lon, attempts=DEFAULT_ATTEMPTS,
                   refinement_attempts=DEFAULT_REFINEMENT_ATTEMPTS,
                   size_m=SHAPE_HALF_SIZE_M, ai_rounds=DEFAULT_AI_ROUNDS,
                   target_length_km=4.0, length_range=None, graph=None):
    if len(points)<3:
        raise ValueError("Нужно минимум 3 точки контура.")
    target_length_km=float(target_length_km)
    if not math.isfinite(target_length_km) or not 1<=target_length_km<=100:
        raise ValueError("Длина должна быть от 1 до 100 км.")
    center_lat,center_lon=float(center_lat),float(center_lon)
    print("\n========== ОПТИМИЗАЦИЯ ==========")
    print(f"Целевая длина: {target_length_km:.2f} км; лимит построений: {MAX_ROUTE_BUILDS}")
    total_started=time.perf_counter()
    graph_started = time.perf_counter()
    if graph is None:
        graph = load_graph(center_lat, center_lon)
    graph_time = time.perf_counter() - graph_started
    timing={"graph_loading":graph_time,"route_building":0.0,"scoring":0.0,"planner":0.0,"critic":0.0,"total":0.0}
    history=[]; evaluated=set(); route_build_count=0; cache_hits=0; ai_used=False; ai_call_count=0; ai_log=[]
    rng=random.Random(42)

    def evaluate(params,label):
        nonlocal route_build_count,cache_hits
        if route_build_count>=MAX_ROUTE_BUILDS:
            return None
        params = (*params[:5], 1, (1.0,))
        scale, angle, dx, dy, size_factor, layer_count, layer_scales = params
        # Rotate and scale around a point on the outline. Its road node is
        # the start and finish for every alternative at this location.
        transformed = transform_points(points, scale, angle, 0, 0)
        anchor_x, anchor_y = transformed[0]
        transformed = [[.5 + (x - anchor_x), .5 + (y - anchor_y)] for x, y in transformed]
        key = parameters_cache_key((scale, angle, size_factor))
        if key in evaluated:
            cache_hits += 1
            return None
        evaluated.add(key)
        effective_size=size_m*size_factor
        layers=make_layers(transformed,layer_count,layer_scales)
        route_build_count += 1
        try:
            started=time.perf_counter()
            route,length_m=build_route(transformed,graph=graph,center_lat=center_lat,center_lon=center_lon,size_m=effective_size,return_length=True,layers=layers)
            elapsed=time.perf_counter()-started; timing["route_building"]+=elapsed
            actual=length_m/1000
            score_started=time.perf_counter()
            score=calculate_score(layers,route,center_lat,center_lon,effective_size,target_length_km)
            timing["scoring"]+=time.perf_counter()-score_started
            if not math.isfinite(score):
                return None
            result={"points":transformed,"layers":layers,"route":route,"score":score,"scale":scale,"angle":angle,"dx":dx,"dy":dy,"size_factor":size_factor,"effective_size_m":effective_size,"layer_count":layer_count,"layer_scales":list(layer_scales),"actual_length_km":actual,"target_length_km":target_length_km,"length_difference_km":abs(actual-target_length_km)}
            history.append(result)
            print(f"{label}: score={score:.2f}; length={actual:.2f} км; layers={layer_count}; size_factor={size_factor:.2f}; time={elapsed:.2f}с")
            return result
        except ValueError as error:
            print(f"{label}: ошибка построения: {error}")
            return None

    def update(candidate,best):
        if candidate is not None and candidate["score"]<best["score"]:
            print("Найден новый лучший вариант!"); return candidate
        return best

    perimeter = LineString([*points, points[0]]).length * 2 * size_m
    seed_factor = max(MIN_SIZE_FACTOR, min(MAX_SIZE_FACTOR, target_length_km * 850 / perimeter))
    base=(1.0,0.0,0.0,0.0,seed_factor,1,(1.0,))
    original=evaluate(base,"Исходный маршрут")
    if original is None:
        for angle, dx, dy, factor in ((30, 0, 0, 1), (-30, 0, 0, 1), (0, .08, 0, .8), (0, -.08, 0, .8)):
            original = evaluate((1.0, angle, dx, dy, seed_factor * factor, 1, (1.0,)), "Соседний вариант контура")
            if original is not None:
                break
        else:
            raise ValueError("Не удалось соединить точки контура пешеходными дорожками. Выберите другой старт.")
    best=original; original_score=original["score"]

    print("\n========== AI-ПЛАНИРОВЩИК ==========")
    started=time.perf_counter(); ai_call_count+=1
    try:
        params,reason=ask_planner(points,target_length_km); ai_used=True
        ai_log.append({"agent":"planner","reason":reason})
        best=update(evaluate(params,"AI-планировщик"),best)
    except Exception as error:
        print("[AI] Ошибка планировщика:",error)
    finally:
        timing["planner"]+=time.perf_counter()-started

    print("\n========== ПОИСК ДЛИНЫ И ЧИСЛА СЛОЁВ ==========")
    # Сначала пробуем приблизительно подобрать размер, затем варианты числа слоёв.
    current_factor=best["size_factor"]
    predicted=current_factor*target_length_km/max(best["actual_length_km"],0.1)
    predicted=max(MIN_SIZE_FACTOR,min(MAX_SIZE_FACTOR,predicted))
    candidates=[]
    for factor in [predicted,current_factor+(predicted-current_factor)*0.55,current_factor*1.25,current_factor*1.5]:
        candidates.append((best["scale"],best["angle"],best["dx"],best["dy"],max(MIN_SIZE_FACTOR,min(MAX_SIZE_FACTOR,factor)),best["layer_count"],tuple(best["layer_scales"])))
    for angle in (-30, 30):
        candidates.append((1.0, angle, 0.0, 0.0, seed_factor, 1, (1.0,)))
    for i,params in enumerate(candidates,1):
        if route_build_count>=MAX_ROUTE_BUILDS: break
        best=update(evaluate(params,f"Поиск длины {i}"),best)

    print("\n========== УТОЧНЕНИЕ ГЕОМЕТРИИ ==========")
    for i in range(refinement_attempts):
        if route_build_count>=MAX_ROUTE_BUILDS: break
        progress=1-i/max(refinement_attempts,1)
        params=(best["scale"],best["angle"]+rng.uniform(-12*progress-2,12*progress+2),max(MIN_SHIFT,min(MAX_SHIFT,best["dx"]+rng.uniform(-0.035,0.035))),max(MIN_SHIFT,min(MAX_SHIFT,best["dy"]+rng.uniform(-0.035,0.035))),best["size_factor"],best["layer_count"],tuple(best["layer_scales"]))
        best=update(evaluate(params,f"Уточнение {i+1}"),best)

    print("\n========== AI-КРИТИК ==========")
    for round_number in range(1,ai_rounds+1):
        if route_build_count>=MAX_ROUTE_BUILDS: break
        started=time.perf_counter(); ai_call_count+=1
        try:
            candidates,reason=ask_critic(points,history,best,round_number,target_length_km); ai_used=True
            ai_log.append({"agent":"critic","round":round_number,"reason":reason,"candidates_count":len(candidates)})
            for i,params in enumerate(candidates,1):
                if route_build_count>=MAX_ROUTE_BUILDS: break
                best=update(evaluate(params,f"AI-критик {round_number}.{i}"),best)
        except Exception as error:
            print("[AI] Ошибка критика:",error)
        finally:
            timing["critic"]+=time.perf_counter()-started

    if length_range is not None:
        low, high = length_range
        history = [item for item in history if low <= item["actual_length_km"] <= high]
        if not history:
            raise ValueError(f"Не найден маршрут от {low:g} до {high:g} км. Выберите другой старт или измените дистанцию.")
        best = min(history, key=lambda item: item["score"])

    if length_range is None:
        near_target = [item for item in history if item["length_difference_km"] <= target_length_km * .15]
        if near_target:
            best = min(near_target, key=lambda item: item["score"])

    improvement=original_score-best["score"]
    improvement_percent=improvement/original_score*100 if original_score>0 else 0.0
    timing["total"]=time.perf_counter()-total_started
    difference=best["length_difference_km"]
    length_reached=difference<=target_length_km*0.10
    print("\n========== РЕЗУЛЬТАТ ==========")
    print(f"Исходная оценка: {original_score:.2f}; лучшая: {best['score']:.2f}; улучшение: {improvement_percent:.2f}%")
    print(f"Длина: {best['actual_length_km']:.2f}/{target_length_km:.2f} км; отклонение: {difference:.2f} км")
    print(f"Слоёв: {best['layer_count']}; масштабы слоёв: {best['layer_scales']}; физический размер: {best['effective_size_m']:.0f} м")
    print(f"Параметры: scale={best['scale']:.3f}, angle={best['angle']:.2f}, dx={best['dx']:.3f}, dy={best['dy']:.3f}, size_factor={best['size_factor']:.3f}")
    print(f"AI-вызовов: {ai_call_count}; построено маршрутов: {route_build_count}; повторов: {cache_hits}")
    for name,value in timing.items(): print(f"{name}: {value:.2f} сек.")
    print("Целевая длина достигнута!" if length_reached else "ВНИМАНИЕ: целевая длина не достигнута.")

    # Два независимых представления уже построенных кандидатов:
    # 1) лучшее общее сходство с контуром;
    # 2) более плавный маршрут с меньшим числом резких поворотов и повторов.
    def smoothness(candidate):
        local = to_local_coordinates(candidate["route"], center_lat, center_lon)
        turns = calculate_turn_penalty(local)
        repeated = calculate_repeated_edge_penalty(local)
        return turns * 0.35 + repeated * 100.0

    smooth_pool = [item for item in history if item is not best]
    # Предпочитаем кандидатов с близкой целевой длиной, но не исключаем
    # другие варианты, если подходящих по длине нет.
    length_tolerance = max(0.5, target_length_km * 0.20)
    near_length = [item for item in smooth_pool
                   if item["length_difference_km"] <= length_tolerance]
    if near_length:
        smooth_pool = near_length
    smooth_candidate = min(smooth_pool, key=smoothness) if smooth_pool else best

    def public_candidate(item, title, description, kind):
        return {
            "title": title,
            "description": description,
            "kind": kind,
            "route": item["route"],
            "points": item["points"],
            "size_m": item["effective_size_m"],
            "actual_length_km": item["actual_length_km"],
            "target_length_km": item["target_length_km"],
            "score": item["score"],
            "smoothness_score": round(smoothness(item), 3),
        }

    routes = [
        public_candidate(
            best,
            "Вариант 1 — ближе к рисунку",
            "Приоритет — общее сходство с исходным контуром и целевая длина.",
            "shape",
        ),
        public_candidate(
            smooth_candidate,
            "Вариант 2 — более плавный",
            "Приоритет — меньше резких поворотов и повторно пройденных участков.",
            "smooth",
        ),
    ]
    # Если поиск нашёл только один уникальный маршрут, не показываем его дважды.
    if routes[0]["route"] == routes[1]["route"]:
        routes = routes[:1]

    best.update({"routes": routes, "ai_used":ai_used,"ai_log":ai_log,"ai_call_count":ai_call_count,"original_score":original_score,"improvement_percent":improvement_percent,"timing":timing,"route_build_count":route_build_count,"cache_hits":cache_hits,"length_reached":length_reached,"history_count":len(history)})
    return best

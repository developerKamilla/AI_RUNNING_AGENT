import os
import math
import ast

import numpy as np
import osmnx as ox
import networkx as nx

# Радиус bbox дорожного графа (м). Меньше — быстрее скачивание и фильтрация,
# а контур прогулки (обычно 0.7–4 км) всё равно помещается с запасом.
GRAPH_DIST = 3000
SHAPE_HALF_SIZE_M = 350
GRAPH_FOLDER = "graphs"
MAX_SNAP_DISTANCE_M = 1500
GRAPH_FILTER_VERSION = "v3_layers"

RESTRICTED_ACCESS = {"no", "private", "agricultural", "forestry", "delivery", "customers"}
ALLOWED_FOOT_ACCESS = {"yes", "designated", "permissive", "official"}
FORBIDDEN_HIGHWAYS = {
    "motorway", "motorway_link", "trunk", "trunk_link", "raceway",
    "proposed", "construction", "abandoned", "platform",
}
HIGHWAY_COST_MULTIPLIERS = {
    "footway": 0.85, "pedestrian": 0.85, "path": 0.90, "steps": 1.0,
    "living_street": 0.95, "residential": 1.0, "service": 1.10,
    "unclassified": 1.10, "tertiary": 1.20, "tertiary_link": 1.30,
    "secondary": 1.50, "secondary_link": 1.70, "primary": 2.0,
    "primary_link": 2.20, "track": 1.10, "cycleway": 1.15,
}
DEFAULT_HIGHWAY_MULTIPLIER = 1.15

os.makedirs(GRAPH_FOLDER, exist_ok=True)
ox.settings.requests_timeout = 180
ox.settings.use_cache = True
ox.settings.log_console = True
# Overpass можно переопределить через .env (OVERPASS_URL), если сервер тормозит.
ox.settings.overpass_url = os.getenv(
    "OVERPASS_URL", "https://maps.vk.com/osm/tools/overpass/api"
)


def get_tag_values(value):
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            result.extend(get_tag_values(item))
        return result
    if not isinstance(value, str):
        return [str(value).strip().lower()]
    value = value.strip()
    if not value:
        return []
    if value.startswith("[") and value.endswith("]"):
        try:
            parsed = ast.literal_eval(value)
            if isinstance(parsed, (list, tuple, set)):
                return get_tag_values(parsed)
        except (ValueError, SyntaxError):
            pass
    return [item.strip().lower() for item in value.split(";") if item.strip()]


def get_first_tag(data, key, default=None):
    values = get_tag_values(data.get(key))
    return values[0] if values else default


def has_tag_value(data, key, values):
    return bool(set(get_tag_values(data.get(key))).intersection(values))


def is_edge_allowed_for_pedestrians(data):
    highway = get_first_tag(data, "highway")
    if highway is None or highway in FORBIDDEN_HIGHWAYS:
        return False
    if has_tag_value(data, "foot", RESTRICTED_ACCESS):
        return False
    foot_values = set(get_tag_values(data.get("foot")))
    explicit_foot_permission = bool(foot_values.intersection(ALLOWED_FOOT_ACCESS))
    if has_tag_value(data, "motorroad", {"yes"}):
        return False
    if has_tag_value(data, "access", RESTRICTED_ACCESS) and not explicit_foot_permission:
        return False
    if has_tag_value(data, "foot", {"use_sidepath", "dismount"}):
        return False
    return True


def get_edge_route_cost(data):
    length = data.get("length")
    if length is None or float(length) <= 0:
        return float("inf")
    highway = get_first_tag(data, "highway")
    multiplier = HIGHWAY_COST_MULTIPLIERS.get(highway, DEFAULT_HIGHWAY_MULTIPLIER)
    if has_tag_value(data, "foot", {"designated"}):
        multiplier *= 0.90
    if has_tag_value(data, "sidewalk", {"both", "left", "right"}):
        multiplier *= 0.95
    return float(length) * multiplier


def filter_walking_graph(graph):
    if graph is None or graph.number_of_nodes() == 0:
        raise ValueError("Получен пустой дорожный граф.")
    remove = []
    total = graph.number_of_edges()
    for u, v, key, data in graph.edges(keys=True, data=True):
        if not is_edge_allowed_for_pedestrians(data):
            remove.append((u, v, key))
            continue
        cost = get_edge_route_cost(data)
        if not math.isfinite(cost):
            remove.append((u, v, key))
        else:
            data["route_cost"] = cost
    graph.remove_edges_from(remove)
    isolated = list(nx.isolates(graph))
    graph.remove_nodes_from(isolated)

    # Оставляем крупнейшую связную компоненту: иначе отдельные участки
    # маршрута могут оказаться в разных «островах» и путь не построится.
    components = list(nx.connected_components(graph.to_undirected()))
    if components:
        largest = max(components, key=len)
        if len(largest) < graph.number_of_nodes():
            print(f"[OSM FILTER] Оставляем крупнейшую компоненту: {len(largest)} из {graph.number_of_nodes()} узлов")
            graph = graph.subgraph(largest).copy()

    print(f"[OSM FILTER] Всего рёбер: {total}; удалено: {len(remove)}; осталось: {graph.number_of_edges()}")
    if graph.number_of_edges() == 0:
        raise ValueError("После фильтрации не осталось доступных пешеходных дорог.")
    return graph


def get_graph_filename(center_lat, center_lon, dist=GRAPH_DIST):
    return os.path.join(GRAPH_FOLDER, f"walk_{GRAPH_FILTER_VERSION}_{round(float(center_lat), 3)}_{round(float(center_lon), 3)}_{int(dist)}.graphml")


def load_graph(center_lat, center_lon, dist=GRAPH_DIST):
    center_lat, center_lon, dist = float(center_lat), float(center_lon), int(dist)
    if not -90 <= center_lat <= 90 or not -180 <= center_lon <= 180:
        raise ValueError("Некорректные координаты центра.")
    if dist < 500:
        raise ValueError("Слишком маленькая область дорожного графа.")
    path = get_graph_filename(center_lat, center_lon, dist)
    graph = None
    if os.path.exists(path):
        print(f"[OSM] Загружаем граф из кэша: {path}")
        try:
            graph = ox.load_graphml(path)
            if graph.number_of_nodes() < 2:
                graph = None
        except Exception as error:
            print("[OSM] Ошибка чтения кэша:", error)
            graph = None
    if graph is None:
        print(f"[OSM] Скачиваем пешеходную сеть: {center_lat}, {center_lon}, bbox {dist} м")
        try:
            graph = ox.graph_from_point((center_lat, center_lon), dist=dist, dist_type="bbox", network_type="walk", simplify=True, retain_all=True, truncate_by_edge=True)
        except Exception as error:
            raise ValueError("Не удалось загрузить пешеходную сеть. Попробуй другое место или повтори позже.") from error
    graph = filter_walking_graph(graph)
    ox.save_graphml(graph, path)
    print(f"[OSM] Итоговый граф: {graph.number_of_nodes()} узлов, {graph.number_of_edges()} рёбер")
    return graph


def normalized_points_to_geo(points, center_lat, center_lon, size_m=SHAPE_HALF_SIZE_M):
    meters_lon = 111320 * math.cos(math.radians(float(center_lat)))
    if abs(meters_lon) < 1:
        raise ValueError("Выбранная широта не поддерживается.")
    result = []
    for x, y in points:
        result.append([
            float(center_lon) + (float(x) - 0.5) * 2 * float(size_m) / meters_lon,
            float(center_lat) + (0.5 - float(y)) * 2 * float(size_m) / 111320,
        ])
    return result


def remove_consecutive_duplicates(nodes):
    result = []
    for node in nodes:
        if not result or node != result[-1]:
            result.append(node)
    return result


def calculate_route_length(route_nodes, graph):
    total = 0.0
    for u, v in zip(route_nodes, route_nodes[1:]):
        data = graph.get_edge_data(u, v)
        if not data:
            raise ValueError(f"В графе отсутствует ребро {u} -> {v}.")
        lengths = [float(edge["length"]) for edge in data.values() if edge.get("length") is not None]
        if not lengths:
            raise ValueError("У дорожного участка отсутствует длина.")
        total += min(lengths)
    return total


def _graph_node_arrays(graph):
    """Возвращает кэш координат узлов (nodes, lons, lats).

    Кэш хранится в атрибутах графа, чтобы не пересобирать массивы на каждой
    итерации оптимизации.
    """
    cached = graph.graph.get("_route_ai_node_arrays")
    if cached is not None:
        return cached

    nodes = list(graph.nodes)
    lons = np.array([float(graph.nodes[n]["x"]) for n in nodes], dtype=float)
    lats = np.array([float(graph.nodes[n]["y"]) for n in nodes], dtype=float)
    cached = (nodes, lons, lats)
    graph.graph["_route_ai_node_arrays"] = cached
    return cached


def _nearest_node(nodes, lons, lats, lon, lat):
    """Ближайший узел к точке через векторный пересчёт (без scikit-learn)."""
    meters_lon = 111320.0 * math.cos(math.radians(lat))
    dlat = (lats - lat) * 111320.0
    dlon = (lons - lon) * meters_lon
    d2 = dlat * dlat + dlon * dlon
    index = int(np.argmin(d2))
    return nodes[index], math.sqrt(float(d2[index]))


def snap_points_to_nodes(geo_points, graph):
    if not geo_points:
        raise ValueError("Нет контрольных точек.")

    nodes, lons, lats = _graph_node_arrays(graph)

    if len(nodes) == 0:
        raise ValueError("Дорожный граф пуст.")

    snapped, distances = [], []

    for lon, lat in geo_points:
        node, distance = _nearest_node(nodes, lons, lats, float(lon), float(lat))
        snapped.append(node)
        distances.append(distance)

    max_distance = max(distances, default=0.0)
    print(f"[ROUTE] Контрольных точек: {len(snapped)}; уникальных узлов: {len(set(snapped))}; максимальная привязка: {max_distance:.1f} м")
    if max_distance > MAX_SNAP_DISTANCE_M:
        raise ValueError("Контрольная точка слишком далеко от пешеходной дороги. Уменьши размер контура или увеличь GRAPH_DIST.")
    return snapped, distances


def build_segment(graph, start, end, label=""):
    try:
        path = nx.shortest_path(graph, start, end, weight="route_cost")
    except (nx.NetworkXNoPath, nx.NodeNotFound) as error:
        raise ValueError("Не удалось соединить точки доступными пешеходными дорогами.") from error
    if not path:
        raise ValueError("Получен пустой участок маршрута.")
    length = calculate_route_length(path, graph)
    if label:
        print(f"[ROUTE] {label}: {len(path)} узлов, {length:.1f} м")
    return path


def _check_points_inside_graph(geo_points, graph):
    if graph.number_of_nodes() == 0:
        raise ValueError("Дорожный граф пуст.")
    _, lons, lats = _graph_node_arrays(graph)
    margin = 0.012  # небольшой запас в градусах; окончательная проверка — расстояние привязки
    min_lon, max_lon = float(lons.min()), float(lons.max())
    min_lat, max_lat = float(lats.min()), float(lats.max())
    for lon, lat in geo_points:
        if not (min_lon - margin <= lon <= max_lon + margin and min_lat - margin <= lat <= max_lat + margin):
            raise ValueError("Контур вышел за пределы загруженного дорожного графа. Увеличь GRAPH_DIST.")


def _build_closed_loop(layer_points, graph, center_lat, center_lon, size_m, layer_index):
    geo = normalized_points_to_geo(layer_points, center_lat, center_lon, size_m)
    _check_points_inside_graph(geo, graph)
    nodes, _ = snap_points_to_nodes(geo, graph)
    nodes = remove_consecutive_duplicates(nodes)
    if len(nodes) > 1 and nodes[0] == nodes[-1]:
        nodes.pop()
    if len(set(nodes)) < 3:
        raise ValueError(f"Слой {layer_index}: слишком мало уникальных дорожных узлов. Увеличь размер слоя.")
    route = []
    pairs = list(zip(nodes, nodes[1:] + nodes[:1]))
    for index, (start, end) in enumerate(pairs, 1):
        segment = build_segment(graph, start, end, f"Слой {layer_index}, участок {index}/{len(pairs)}")
        route.extend(segment if not route else segment[1:])
    route = remove_consecutive_duplicates(route)
    if route[-1] != route[0]:
        route.extend(build_segment(graph, route[-1], route[0])[1:])
    return remove_consecutive_duplicates(route)


def _rotate_closed_loop(loop, start_index):
    core = loop[:-1] if loop[0] == loop[-1] else loop[:]
    rotated = core[start_index:] + core[:start_index]
    return rotated + [rotated[0]]


def build_route(points, graph=None, center_lat=55.7539, center_lon=37.6208,
                size_m=SHAPE_HALF_SIZE_M, graph_dist=GRAPH_DIST,
                return_length=False, layers=None):
    """Строит один маршрут или маршрут из нескольких вложенных замкнутых слоёв.

    layers — список контуров в нормализованных координатах. Если не передан,
    используется points как единственный слой. Возвращает [lon, lat] координаты.
    """
    layer_points = layers if layers is not None else [points]
    if not isinstance(layer_points, (list, tuple)) or not layer_points:
        raise ValueError("Не переданы слои маршрута.")
    if graph is None:
        graph = load_graph(center_lat, center_lon, graph_dist)
    else:
        # Не фильтруем повторно уже подготовленный граф, если веса существуют.
        sample_data = next(iter(graph.edges(data=True)), None)
        if sample_data is None or "route_cost" not in sample_data[2]:
            graph = filter_walking_graph(graph)
    loops = []
    for i, layer in enumerate(layer_points, 1):
        if layer is None or len(layer) < 3:
            raise ValueError(f"Слой {i}: необходимо минимум 3 точки.")
        loops.append(_build_closed_loop(layer, graph, center_lat, center_lon, size_m, i))

    # Начинаем с первого узла внешнего слоя. Каждый следующий слой
    # подключается кратчайшим пешеходным переходом к ближайшей его точке.
    combined = loops[0][:]
    first_node = combined[0]
    current_node = combined[-1]
    connector_lengths = []

    for layer_index, loop in enumerate(loops[1:], 2):
        core = loop[:-1] if loop[0] == loop[-1] else loop[:]
        best_index = min(
            range(len(core)),
            key=lambda idx: ox.distance.great_circle(
                graph.nodes[current_node]["y"], graph.nodes[current_node]["x"],
                graph.nodes[core[idx]]["y"], graph.nodes[core[idx]]["x"]
            )
        )
        rotated = _rotate_closed_loop(loop, best_index)
        connector = build_segment(graph, current_node, rotated[0], f"Переход к слою {layer_index}")
        connector_lengths.append(calculate_route_length(connector, graph))
        combined.extend(connector[1:])
        combined.extend(rotated[1:])
        current_node = combined[-1]

    # Замыкаем весь маршрут к старту внешнего слоя.
    if current_node != first_node:
        closing = build_segment(graph, current_node, first_node, "Возврат к старту")
        connector_lengths.append(calculate_route_length(closing, graph))
        combined.extend(closing[1:])
    combined = remove_consecutive_duplicates(combined)
    if len(combined) < 4 or combined[0] != combined[-1]:
        raise ValueError("Не удалось корректно замкнуть общий маршрут.")
    length_m = calculate_route_length(combined, graph)
    if length_m <= 0:
        raise ValueError("Получена нулевая длина маршрута.")
    coords = [[float(graph.nodes[n]["x"]), float(graph.nodes[n]["y"])] for n in combined]
    print(f"[ROUTE] Построен маршрут из {len(loops)} слоёв; точек: {len(coords)}; длина: {length_m/1000:.2f} км")
    if return_length:
        return coords, length_m
    return coords

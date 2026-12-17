import os
import math
import ast

import osmnx as ox
import networkx as nx

GRAPH_DIST = 12000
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
ox.settings.overpass_url = "https://maps.vk.com/osm/tools/overpass/api"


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
            graph = ox.load_graphml(path, edge_dtypes={"route_cost": float})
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
        total += float(min(data.values(), key=lambda edge: edge["route_cost"])["length"])
    return total


def snap_points_to_nodes(geo_points, graph):
    if not geo_points:
        raise ValueError("Нет контрольных точек.")
    xs, ys = [p[0] for p in geo_points], [p[1] for p in geo_points]
    nodes, distances = ox.distance.nearest_nodes(graph, X=xs, Y=ys, return_dist=True)
    nodes = list(nodes)
    distances = [float(d) for d in distances]
    if len(nodes) != len(geo_points):
        raise ValueError("Не удалось привязать все контрольные точки к графу.")
    max_distance = max(distances, default=0.0)
    print(f"[ROUTE] Контрольных точек: {len(nodes)}; уникальных узлов: {len(set(nodes))}; максимальная привязка: {max_distance:.1f} м")
    if max_distance > MAX_SNAP_DISTANCE_M:
        raise ValueError("Контрольная точка слишком далеко от пешеходной дороги. Уменьши размер контура или увеличь GRAPH_DIST.")
    return nodes, distances


def build_segment(graph, start, end, label="", guide=None):
    weight = "route_cost"
    if guide is not None:
        (lon_a, lat_a), (lon_b, lat_b) = guide
        meters_lon = 111320 * math.cos(math.radians(lat_a))
        dx, dy = (lon_b - lon_a) * meters_lon, (lat_b - lat_a) * 111320
        squared_length = dx * dx + dy * dy
        nodes = graph.nodes

        def weight(u, v, edges):
            a, b = nodes[u], nodes[v]
            x = ((a["x"] + b["x"]) / 2 - lon_a) * meters_lon
            y = ((a["y"] + b["y"]) / 2 - lat_a) * 111320
            position = min(1, max(0, (x * dx + y * dy) / squared_length)) if squared_length else 0
            distance = math.hypot(x - position * dx, y - position * dy)
            return min(edge["route_cost"] for edge in edges.values()) * (1 + min(distance / 55, 8))

    try:
        path = nx.shortest_path(graph, start, end, weight=weight)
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
    xs = [float(data["x"]) for _, data in graph.nodes(data=True)]
    ys = [float(data["y"]) for _, data in graph.nodes(data=True)]
    margin = 0.012  # небольшой запас в градусах; окончательная проверка — расстояние привязки
    for lon, lat in geo_points:
        if not (min(xs) - margin <= lon <= max(xs) + margin and min(ys) - margin <= lat <= max(ys) + margin):
            raise ValueError("Контур вышел за пределы загруженного дорожного графа. Увеличь GRAPH_DIST.")


def _build_closed_loop(layer_points, graph, center_lat, center_lon, size_m, layer_index):
    geo = normalized_points_to_geo(layer_points, center_lat, center_lon, size_m)
    _check_points_inside_graph(geo, graph)
    nodes, _ = snap_points_to_nodes(geo, graph)
    if len(set(nodes)) < 3:
        raise ValueError(f"Слой {layer_index}: слишком мало уникальных дорожных узлов. Увеличь размер слоя.")
    route = []
    for i, start in enumerate(nodes):
        j = (i + 1) % len(nodes)
        end = nodes[j]
        if start == end:
            continue
        segment = build_segment(graph, start, end, f"Слой {layer_index}, участок {i+1}/{len(nodes)}",
                                guide=(geo[i], geo[j]))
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
    coords = [[float(graph.nodes[first_node]["x"]), float(graph.nodes[first_node]["y"])]]
    for u, v in zip(combined, combined[1:]):
        edge = min(graph[u][v].values(), key=lambda item: item["route_cost"])
        end = [float(graph.nodes[v]["x"]), float(graph.nodes[v]["y"])]
        geometry = edge.get("geometry")
        if geometry is not None:
            line = list(geometry.coords)
            if math.dist(coords[-1], line[0]) > math.dist(coords[-1], line[-1]):
                line.reverse()
            coords.extend([list(point) for point in line[1:-1]])
        coords.append(end)
    print(f"[ROUTE] Построен маршрут из {len(loops)} слоёв; точек: {len(coords)}; длина: {length_m/1000:.2f} км")
    if return_length:
        return coords, length_m
    return coords

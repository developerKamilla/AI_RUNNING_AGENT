
import os
import math

import osmnx as ox
import networkx as nx


GRAPH_DIST = 1800
SHAPE_HALF_SIZE_M = 350

GRAPH_FOLDER = "graphs"

os.makedirs(GRAPH_FOLDER, exist_ok=True)

ox.settings.requests_timeout = 180
ox.settings.use_cache = True
ox.settings.log_console = True
ox.settings.overpass_url = (
    "https://maps.vk.com/osm/tools/overpass/api"
)


def get_graph_filename(center_lat, center_lon, dist=GRAPH_DIST):
    lat_key = round(float(center_lat), 3)
    lon_key = round(float(center_lon), 3)

    return os.path.join(
        GRAPH_FOLDER,
        f"walk_{lat_key}_{lon_key}_{dist}.graphml"
    )


def load_graph(center_lat, center_lon, dist=GRAPH_DIST):
    """Загружает пешеходный граф или берёт его из кэша."""

    center_lat = float(center_lat)
    center_lon = float(center_lon)

    if not -90 <= center_lat <= 90:
        raise ValueError("Некорректная широта")

    if not -180 <= center_lon <= 180:
        raise ValueError("Некорректная долгота")

    graph_file = get_graph_filename(
        center_lat,
        center_lon,
        dist
    )

    if os.path.exists(graph_file):
        print(f"Загружаем граф из кэша: {graph_file}")

        try:
            graph = ox.load_graphml(graph_file)

            if len(graph.nodes) >= 2:
                return graph

        except Exception as error:
            print("Не удалось прочитать кэш:", error)

        print("Пересоздаём граф.")

    print(
        f"Скачиваем дорожную сеть вокруг "
        f"{center_lat}, {center_lon}"
    )

    try:
        graph = ox.graph_from_point(
            (center_lat, center_lon),
            dist=dist,
            network_type="walk",
            simplify=True
        )

    except Exception as error:
        raise ValueError(
            "Не удалось загрузить дорожную сеть. "
            "Попробуй выбрать другое место."
        ) from error

    if len(graph.nodes) < 2:
        raise ValueError(
            "В выбранном районе недостаточно дорог."
        )

    ox.save_graphml(graph, graph_file)

    print(
        f"Граф загружен: {len(graph.nodes)} узлов, "
        f"{len(graph.edges)} рёбер"
    )

    return graph


def normalized_points_to_geo(
    points,
    center_lat,
    center_lon,
    size_m=SHAPE_HALF_SIZE_M
):
    """Переводит нормализованные точки в координаты карты."""

    meters_per_degree_lat = 111320

    meters_per_degree_lon = (
        111320 * math.cos(math.radians(center_lat))
    )

    if abs(meters_per_degree_lon) < 1:
        raise ValueError("Выбранная широта не поддерживается")

    result = []

    for x, y in points:
        lon = (
            center_lon
            + (float(x) - 0.5) * 2 * size_m
            / meters_per_degree_lon
        )

        lat = (
            center_lat
            + (0.5 - float(y)) * 2 * size_m
            / meters_per_degree_lat
        )

        result.append([lon, lat])

    return result


def remove_consecutive_duplicates(nodes):
    """Удаляет подряд идущие одинаковые узлы."""

    if not nodes:
        return []

    result = [nodes[0]]

    for node in nodes[1:]:
        if node != result[-1]:
            result.append(node)

    return result


def remove_repeated_loops(nodes):
    """
    Убирает локальные петли в последовательности узлов.

    Если путь повторно приходит в уже посещённый узел,
    промежуточный цикл удаляется.
    """

    result = []
    positions = {}

    for node in nodes:
        if node in positions:
            keep_index = positions[node]

            removed = result[keep_index + 1:]

            for old_node in removed:
                positions.pop(old_node, None)

            result = result[:keep_index + 1]

        else:
            positions[node] = len(result)
            result.append(node)

    return result


def build_route(
    points,
    graph=None,
    center_lat=55.7539,
    center_lon=37.6208,
    size_m=SHAPE_HALF_SIZE_M
):
    """
    Строит замкнутый маршрут через контрольные точки
    по реальным пешеходным дорогам.
    """

    if len(points) < 3:
        raise ValueError(
            "Для построения маршрута нужно минимум 3 точки"
        )

    if graph is None:
        graph = load_graph(center_lat, center_lon)

    geo_points = normalized_points_to_geo(
        points,
        center_lat,
        center_lon,
        size_m
    )

    nodes = [
        ox.distance.nearest_nodes(
            graph,
            X=lon,
            Y=lat
        )
        for lon, lat in geo_points
    ]

    # Убираем соседние контрольные точки,
    # которые попали на один и тот же дорожный узел.
    nodes = remove_consecutive_duplicates(nodes)

    if len(nodes) > 1 and nodes[0] == nodes[-1]:
        nodes.pop()

    if len(set(nodes)) < 3:
        raise ValueError(
            "Слишком много контрольных точек попало "
            "на одни и те же дороги. Увеличь размер контура."
        )

    print("Контрольных точек после очистки:", len(nodes))

    route_nodes = []

    pairs = list(zip(nodes, nodes[1:] + nodes[:1]))

    for index, (start, end) in enumerate(pairs):
        try:
            segment = nx.shortest_path(
                graph,
                start,
                end,
                weight="length"
            )

        except nx.NetworkXNoPath as error:
            raise ValueError(
                "Не удалось соединить контрольные точки дорогами. "
                "Попробуй выбрать другое место."
            ) from error

        if route_nodes:
            route_nodes.extend(segment[1:])
        else:
            route_nodes.extend(segment)

        print(
            f"Участок {index + 1}/{len(pairs)} построен"
        )



    # Замыкаем маршрут.
    if route_nodes and route_nodes[-1] != route_nodes[0]:
        try:
            closing_segment = nx.shortest_path(
                graph,
                route_nodes[-1],
                route_nodes[0],
                weight="length"
            )

            route_nodes.extend(closing_segment[1:])

        except nx.NetworkXNoPath as error:
            raise ValueError(
                "Не удалось замкнуть маршрут."
            ) from error

    route_nodes = remove_consecutive_duplicates(route_nodes)

    route_coordinates = [
        [
            float(graph.nodes[node]["x"]),
            float(graph.nodes[node]["y"])
        ]
        for node in route_nodes
    ]

    print("Маршрут построен!")
    print("Точек маршрута:", len(route_coordinates))

    return route_coordinates

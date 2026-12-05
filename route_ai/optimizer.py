
import math
import random

import numpy as np
from shapely.geometry import LineString

from route_ai.osm_router import (
    load_graph,
    build_route,
    normalized_points_to_geo,
    SHAPE_HALF_SIZE_M,
)


def transform_points(points, scale, angle, dx, dy):
    """Масштабирует, поворачивает и перемещает контур."""

    angle = math.radians(angle)

    cos_a = math.cos(angle)
    sin_a = math.sin(angle)

    result = []

    for x, y in points:
        x -= 0.5
        y -= 0.5

        x *= scale
        y *= scale

        new_x = x * cos_a - y * sin_a
        new_y = x * sin_a + y * cos_a

        new_x += 0.5 + dx
        new_y += 0.5 + dy

        result.append([
            float(new_x),
            float(new_y)
        ])

    return result


def to_local_coordinates(coordinates, center_lat, center_lon):
    """Переводит координаты карты в локальные метры."""

    result = []

    for lon, lat in coordinates:
        x = (
            lon - center_lon
        ) * 111320 * math.cos(math.radians(center_lat))

        y = (
            lat - center_lat
        ) * 111320

        result.append((x, y))

    return result


def sample_line(line, count=120):
    """Равномерно берёт точки вдоль линии."""

    if line.length <= 0:
        return []

    return [
        line.interpolate(i / (count - 1), normalized=True)
        for i in range(count)
    ]


def calculate_turn_penalty(coordinates):
    """
    Штрафует очень резкие развороты.

    Обычные повороты на перекрёстках не штрафуются сильно.
    """

    if len(coordinates) < 3:
        return 0.0

    penalties = []

    for i in range(1, len(coordinates) - 1):
        ax = coordinates[i][0] - coordinates[i - 1][0]
        ay = coordinates[i][1] - coordinates[i - 1][1]

        bx = coordinates[i + 1][0] - coordinates[i][0]
        by = coordinates[i + 1][1] - coordinates[i][1]

        len_a = math.hypot(ax, ay)
        len_b = math.hypot(bx, by)

        if len_a < 1 or len_b < 1:
            continue

        cosine = (
            ax * bx + ay * by
        ) / (len_a * len_b)

        cosine = max(-1.0, min(1.0, cosine))

        angle = math.degrees(math.acos(cosine))

        # Штрафуем только повороты круче 120 градусов.
        penalty = max(0.0, angle - 120.0)

        penalties.append(penalty)

    if not penalties:
        return 0.0

    return float(np.mean(penalties))


def calculate_repeated_edge_penalty(coordinates):
    """
    Определяет, какая доля маршрута повторно проходит
    по уже использованным участкам.
    """

    if len(coordinates) < 3:
        return 0.0

    edges = set()
    repeated_length = 0.0
    total_length = 0.0

    for a, b in zip(coordinates, coordinates[1:]):
        edge = (
            (round(a[0], 6), round(a[1], 6)),
            (round(b[0], 6), round(b[1], 6))
        )

        reverse_edge = (edge[1], edge[0])

        length = math.hypot(
            b[0] - a[0],
            b[1] - a[1]
        )

        total_length += length

        if edge in edges or reverse_edge in edges:
            repeated_length += length
        else:
            edges.add(edge)

    if total_length <= 0:
        return 0.0

    return repeated_length / total_length


def calculate_score(
    target_points,
    route,
    center_lat,
    center_lon,
    size_m=SHAPE_HALF_SIZE_M
):
    """
    Общая оценка маршрута.

    Меньше = лучше.

    Учитываем:
    - сходство с контуром;
    - длину маршрута;
    - резкие повороты;
    - повторное прохождение участков.
    """

    if len(target_points) < 3 or len(route) < 3:
        return float("inf")

    target_geo = normalized_points_to_geo(
        target_points,
        center_lat,
        center_lon,
        size_m
    )

    target_geo.append(target_geo[0])

    target_local = to_local_coordinates(
        target_geo,
        center_lat,
        center_lon
    )

    route_local = to_local_coordinates(
        route,
        center_lat,
        center_lon
    )

    target_line = LineString(target_local)
    route_line = LineString(route_local)

    if target_line.length <= 0 or route_line.length <= 0:
        return float("inf")

    target_samples = sample_line(target_line)
    route_samples = sample_line(route_line)

    if not target_samples or not route_samples:
        return float("inf")

    # Насколько маршрут близок к исходному контуру.
    route_to_target = np.mean([
        target_line.distance(point)
        for point in route_samples
    ])

    # Насколько исходный контур покрывается маршрутом.
    target_to_route = np.mean([
        route_line.distance(point)
        for point in target_samples
    ])

    shape_score = (
        route_to_target * 0.5
        + target_to_route * 0.5
    )

    # Штраф за чрезмерную длину.
    length_penalty = route_line.length * 0.012

    # Штраф за резкие развороты.
    turn_penalty = (
        calculate_turn_penalty(route_local) * 0.12
    )

    # Штраф за повторное прохождение дорог.
    repeated_penalty = (
        calculate_repeated_edge_penalty(route_local) * 35
    )

    score = (
        shape_score
        + length_penalty
        + turn_penalty
        + repeated_penalty
    )

    return float(score)


def evaluate_candidate(
    points,
    parameters,
    graph,
    center_lat,
    center_lon,
    size_m=SHAPE_HALF_SIZE_M
):
    """Строит маршрут и вычисляет оценку варианта."""

    scale, angle, dx, dy = parameters

    transformed = transform_points(
        points,
        scale,
        angle,
        dx,
        dy
    )

    # Не допускаем слишком сильного выхода фигуры
    # за границы нормализованной области.
    if any(
        x < -0.15 or x > 1.15 or
        y < -0.15 or y > 1.15
        for x, y in transformed
    ):
        raise ValueError("Контур вышел за допустимую область")

    route = build_route(
        transformed,
        graph=graph,
        center_lat=center_lat,
        center_lon=center_lon,
        size_m=size_m
    )

    score = calculate_score(
        transformed,
        route,
        center_lat,
        center_lon,
        size_m
    )

    if not math.isfinite(score):
        raise ValueError("Получена некорректная оценка")

    return {
        "points": transformed,
        "route": route,
        "score": score,
        "scale": scale,
        "angle": angle,
        "dx": dx,
        "dy": dy,
    }


def optimize_route(
    points,
    center_lat,
    center_lon,
    attempts=50,
    refinement_attempts=40,
    size_m=SHAPE_HALF_SIZE_M
):
    """
    Оптимизация маршрута.

    Этап 1: поиск разных вариантов.
    Этап 2: уточнение около лучшего варианта.
    """

    if len(points) < 3:
        raise ValueError("Для оптимизации нужно минимум 3 точки")

    if attempts < 1:
        raise ValueError("attempts должен быть не меньше 1")

    if refinement_attempts < 0:
        raise ValueError(
            "refinement_attempts не может быть отрицательным"
        )

    center_lat = float(center_lat)
    center_lon = float(center_lon)

    print("\n========== ОПТИМИЗАЦИЯ ==========")
    print(f"Центр маршрута: {center_lat}, {center_lon}")

    graph = load_graph(center_lat, center_lon)

    rng = random.Random(42)

    print("\nСтроим исходный маршрут...")

    original_parameters = (1.0, 0.0, 0.0, 0.0)

    best_result = evaluate_candidate(
        points,
        original_parameters,
        graph,
        center_lat,
        center_lon,
        size_m
    )

    original_score = best_result["score"]
    best_score = original_score

    print(f"Исходная оценка: {original_score:.2f}")

    # ЭТАП 1. ГРУБЫЙ ПОИСК

    print("\n========== ЭТАП 1: ПОИСК ==========")

    for index in range(attempts):
        scale = rng.uniform(0.8, 1.2)
        angle = rng.uniform(-35, 35)
        dx = rng.uniform(-0.1, 0.1)
        dy = rng.uniform(-0.1, 0.1)

        parameters = (scale, angle, dx, dy)

        print(f"\nВариант {index + 1}/{attempts}")

        try:
            candidate = evaluate_candidate(
                points,
                parameters,
                graph,
                center_lat,
                center_lon,
                size_m
            )

            score = candidate["score"]
            print(f"Оценка: {score:.2f}")

            if score < best_score:
                best_result = candidate
                best_score = score

                print("Найден новый лучший вариант!")

        except Exception as error:
            print("Вариант пропущен:", error)

    # ЭТАП 2. УТОЧНЕНИЕ

    print("\n========== ЭТАП 2: УТОЧНЕНИЕ ==========")

    for index in range(refinement_attempts):
        progress = (
            1 - index / max(refinement_attempts, 1)
        )

        scale_radius = 0.015 + 0.10 * progress
        angle_radius = 2.0 + 13.0 * progress
        shift_radius = 0.008 + 0.045 * progress

        scale = best_result["scale"] + rng.uniform(
            -scale_radius,
            scale_radius
        )

        angle = best_result["angle"] + rng.uniform(
            -angle_radius,
            angle_radius
        )

        dx = best_result["dx"] + rng.uniform(
            -shift_radius,
            shift_radius
        )

        dy = best_result["dy"] + rng.uniform(
            -shift_radius,
            shift_radius
        )

        scale = max(0.6, min(1.5, scale))
        dx = max(-0.25, min(0.25, dx))
        dy = max(-0.25, min(0.25, dy))

        parameters = (scale, angle, dx, dy)

        print(
            f"\nУточнение {index + 1}/{refinement_attempts}"
        )

        try:
            candidate = evaluate_candidate(
                points,
                parameters,
                graph,
                center_lat,
                center_lon,
                size_m
            )

            score = candidate["score"]
            print(f"Оценка: {score:.2f}")

            if score < best_score:
                best_result = candidate
                best_score = score

                print("Найден ещё лучший вариант!")

        except Exception as error:
            print("Вариант пропущен:", error)

    improvement = original_score - best_score

    if original_score > 0:
        improvement_percent = (
            improvement / original_score * 100
        )
    else:
        improvement_percent = 0.0

    print("\n========== РЕЗУЛЬТАТ ==========")
    print(f"Исходная оценка: {original_score:.2f}")
    print(f"Лучшая оценка:   {best_score:.2f}")
    print(f"Улучшение:       {improvement:.2f}")
    print(f"Изменение оценки: {improvement_percent:.2f}%")

    print("\nЛучшие параметры:")
    print(f"Масштаб: {best_result['scale']:.4f}")
    print(f"Поворот: {best_result['angle']:.2f}°")
    print(f"Смещение X: {best_result['dx']:.4f}")
    print(f"Смещение Y: {best_result['dy']:.4f}")

    print("\nКоличество попыток:", attempts)
    print("Количество уточнений:", refinement_attempts)

    print("================================")
    print("Оптимизация завершена!")

    return best_result


import cv2
import numpy as np


def extract_control_points(image_path, point_count=24):
    """
    Извлекает равномерно распределённые контрольные точки
    из самого большого контура изображения.
    """

    image = cv2.imread(image_path)

    if image is None:
        raise ValueError("Не удалось загрузить изображение")

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    # Бинаризация изображения
    _, binary = cv2.threshold(
        gray,
        127,
        255,
        cv2.THRESH_BINARY_INV
    )

    contours, _ = cv2.findContours(
        binary,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_NONE
    )

    if not contours:
        raise ValueError("Контур не найден")

    contour = max(contours, key=cv2.contourArea)

    if cv2.contourArea(contour) < 20:
        raise ValueError("Найденный контур слишком маленький")

    perimeter = cv2.arcLength(contour, True)

    if perimeter <= 0:
        raise ValueError("Не удалось определить длину контура")

    # Сначала немного убираем мелкие неровности
    epsilon = 0.003 * perimeter

    simplified = cv2.approxPolyDP(
        contour,
        epsilon,
        True
    )

    points = simplified.reshape(-1, 2).astype(np.float32)

    if len(points) < 3:
        points = contour.reshape(-1, 2).astype(np.float32)

    # Равномерно распределяем точки по длине контура.
    # Это лучше, чем выбирать вершины через linspace:
    # расстояния между точками получаются примерно одинаковыми.
    closed_points = np.vstack([points, points[0]])

    segments = np.diff(closed_points, axis=0)

    segment_lengths = np.linalg.norm(
        segments,
        axis=1
    )

    cumulative_lengths = np.concatenate([
        [0.0],
        np.cumsum(segment_lengths)
    ])

    total_length = cumulative_lengths[-1]

    if total_length <= 0:
        raise ValueError("Контур имеет нулевую длину")

    distances = np.linspace(
        0,
        total_length,
        point_count,
        endpoint=False
    )

    selected = []

    for distance in distances:
        segment_index = np.searchsorted(
            cumulative_lengths,
            distance,
            side="right"
        ) - 1

        segment_index = min(
            segment_index,
            len(segments) - 1
        )

        segment_start = closed_points[segment_index]
        segment_length = segment_lengths[segment_index]

        if segment_length == 0:
            point = segment_start
        else:
            local_distance = (
                distance - cumulative_lengths[segment_index]
            )

            ratio = local_distance / segment_length

            point = (
                segment_start
                + segments[segment_index] * ratio
            )

        selected.append(point)

    return normalize_outline(selected)


def normalize_outline(points):
    coordinates = np.asarray(points, dtype=float)
    low, high = coordinates.min(axis=0), coordinates.max(axis=0)
    span = float(max(high - low))
    if span <= 0:
        raise ValueError("У контура нет различимой формы.")
    return (.5 + .8 * (coordinates - (high + low) / 2) / span).tolist()


def text_route_points(prompt):
    from route_ai.yandex_ai import ask_qwen_json

    from shapely.geometry import Polygon

    system = (
        'Преобразуй форму из запроса в один узнаваемый замкнутый силуэт для GPS-рисунка. '
        'Верни строго объект по примеру {"points":[[50,8],[92,85],[8,85]],"min_km":5,"max_km":7}. '
        'Это пример формата: координаты запрошенной фигуры придумай заново. points — массив '
        'из 3–32 числовых пар [x,y] от 0 до 100 в порядке обхода, y направлена вниз. '
        'У звезды чередуй наружные и внутренние вершины. Сложные объекты упрости до одного '
        'наружного контура. Не повторяй первую точку в конце. При отсутствии формы points=null. '
        'При отсутствии дистанции min_km=max_km=null. Одну дистанцию запиши в оба поля.'
    )
    for correction in ("", " Проверь, что points — массив пар чисел и силуэт не пересекает сам себя."):
        try:
            intent = ask_qwen_json(system + correction, prompt)
        except Exception as error:
            raise ValueError("Не удалось разобрать запрос через Qwen. Повторите или загрузите изображение.") from error

        points = intent.get("points")
        if "points" in intent and points is None:
            raise ValueError("Укажите форму, которую можно нарисовать одним замкнутым контуром.")
        if not isinstance(points, list) or not 3 <= len(points) <= 32 or any(
            not isinstance(point, list) or len(point) != 2
            or any(type(value) not in (float, int) or not 0 <= value <= 100 for value in point)
            for point in points
        ):
            continue
        outline = [point for i, point in enumerate(points) if point != points[i - 1]]
        polygon = Polygon(outline) if len(outline) >= 3 else None
        if polygon is not None and polygon.is_valid and polygon.area > 0:
            break
    else:
        raise ValueError("Не удалось получить замкнутый силуэт. Уточните описание формы.")

    points = normalize_outline(outline)
    low, high = intent.get("min_km"), intent.get("max_km")
    if any(type(value) not in (float, int) for value in (low, high)) or not 1 <= low <= high <= 100:
        raise ValueError("Укажите дистанцию или диапазон от 1 до 100 км.")
    # Для одной целевой дистанции допускаем обычное отклонение поиска в 10%.
    if low == high:
        return points, (max(1, low * .9), min(100, high * 1.1))
    return points, (low, high)

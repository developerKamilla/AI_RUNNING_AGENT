
import cv2
import numpy as np


def extract_control_points(image_path, point_count=12):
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

    height, width = image.shape[:2]

    result = [
        [
            round(float(x / width), 5),
            round(float(y / height), 5)
        ]
        for x, y in selected
    ]

    return result

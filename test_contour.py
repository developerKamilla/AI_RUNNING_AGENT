
import cv2
import numpy as np

from route_ai.contour import extract_control_points

# Создаём тестовое изображение с чёрным квадратом
image = np.full((500, 500, 3), 255, dtype=np.uint8)

cv2.rectangle(
    image,
    (100, 100),
    (400, 400),
    (0, 0, 0),
    -1
)

cv2.imwrite("test_square.png", image)

points = extract_control_points("test_square.png")

print("Контрольные точки:")
for point in points:
    print(point)

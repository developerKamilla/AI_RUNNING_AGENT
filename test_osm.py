
from route_ai.osm_router import build_route

# Тестовый квадрат
points = [
    [0.2, 0.2],
    [0.8, 0.2],
    [0.8, 0.8],
    [0.2, 0.8]
]

route = build_route(points)

print("\nПервые 10 координат маршрута:")
for point in route[:10]:
    print(point)

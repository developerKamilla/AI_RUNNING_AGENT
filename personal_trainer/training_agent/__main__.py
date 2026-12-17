import argparse
import json
import sys
from datetime import date
from pathlib import Path

from .core import recommend
from .qwen import select_workout


def main():
    parser = argparse.ArgumentParser(description="Рекомендация тренировки по профилю JSON")
    parser.add_argument("profile", type=Path)
    parser.add_argument("--qwen", action="store_true", help="разрешить запрос к Yandex AI Studio")
    parser.add_argument("--explain", action="store_true", help="вывести расчёт в stderr")
    parser.add_argument(
        "--garmin", type=date.fromisoformat, metavar="YYYY-MM-DD",
        help="взять данные за указанную дату из Garmin Connect, настройки тренировки из profile",
    )
    args = parser.parse_args()

    try:
        profile = json.loads(args.profile.read_text(encoding="utf-8"))
        if args.garmin is not None:
            from .garmin import load_profile

            profile = load_profile(profile, args.garmin)
        workout, trace = recommend(profile, select_workout if args.qwen else None)
    except RuntimeError as error:
        parser.exit(1, f"Ошибка подключения: {error}\n")
    except (OSError, TypeError, ValueError, KeyError) as error:
        parser.exit(2, f"Ошибка входных данных: {error}\n")

    if args.explain:
        print(json.dumps(trace, ensure_ascii=False, indent=2), file=sys.stderr)
    elif trace["selection"].startswith("fallback:"):
        print(trace["selection"], file=sys.stderr)
    print(json.dumps(workout, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

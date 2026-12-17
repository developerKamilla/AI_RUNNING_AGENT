# templates — интерфейс

* [`index.html`](index.html) — единая страница приложения. Содержит все вкладки:
  **Маршрут** (карта, геокодинг, загрузка изображения, построение), **Тренировка**
  (ручной ввод / Garmin, карточка рекомендации с источниками), **Агент** (чат,
  память, подтверждение, источники), **О проекте** (роли, инструменты,
  ограничения). Данные берёт из эндпоинтов `main.py` (`/geocode`, `/upload`,
  `/api/recommend`, `/api/garmin`, `/api/chat`, `/api/memory`, `/api/agent/info`).
* [`_preview.html`](_preview.html) — превью-версия: `{% include "index.html" %}`,
  чтобы у `index` и `preview` был один источник правды.

Рендерятся Flask-ом на маршрутах `/` и `/preview` с переменной
`yandex_maps_api_key`.

Стили интерфейса находятся в `../static/runform.css`. Фото беговой дорожки — [Jadon Johnson, Unsplash](https://unsplash.com/photos/7Dqwq45QfYo).

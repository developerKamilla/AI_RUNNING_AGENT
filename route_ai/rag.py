
import json
import re
import sys
from pathlib import Path
from typing import Any

from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


# ============================================================
# НАСТРОЙКИ
# ============================================================

INDEX_PATH = Path(__file__).with_name("luzhniki") / "page_index.local.json"

CHUNK_SIZE = 1200
CHUNK_OVERLAP = 200

DEFAULT_TOP_K = 4
MIN_SCORE = 0.025


# ============================================================
# ТЕМАТИКИ ПОИСКА
# ============================================================

INTENTS = {
    "walking": {
        "keywords": [
            "пешком", "пешеход", "прогулка", "пройти",
            "маршрут", "ходьба", "бег", "пробежка",
            "площадь", "набережная", "проход",
            "закрыт для прохода", "временный проход",
        ],
        "boost": [
            "пешеход", "пешком", "проход",
            "прогулка", "набережная", "площадь",
            "благоустройство", "закрыт для прохода",
            "временный проход",
        ],
        "negative": [
            "парковка", "водитель", "автомобильный абонемент",
            "оплата проезда", "транспортный абонемент",
            "положение о доступе транспортных средств",
            "транспортно-пропускная система",
        ],
    },

    "hours": {
        "keywords": [
            "время работы", "режим работы", "часы работы",
            "открыт", "закрыт", "расписание",
            "время посещения",
        ],
        "boost": [
            "режим работы", "часы работы",
            "время посещения", "открыт",
            "закрыт", "расписание",
        ],
        "negative": [],
    },

    "tennis": {
        "keywords": [
            "теннис", "дворец тенниса", "корты",
            "теннисный центр",
        ],
        "boost": [
            "дворец тенниса", "теннисный центр",
            "теннис", "корты",
        ],
        "negative": [],
    },

    "aqua": {
        "keywords": [
            "аквапарк", "аквакомплекс", "бассейн",
            "водный комплекс",
        ],
        "boost": [
            "аквакомплекс", "аквапарк",
            "бассейн", "водный комплекс",
        ],
        "negative": [],
    },

    "vehicle": {
        "keywords": [
            "автомобиль", "машина", "проезд",
            "парковка", "кпп", "транспорт",
            "въезд", "пропуск",
        ],
        "boost": [
            "транспортное средство",
            "положение о доступе транспортных средств",
            "контрольно-пропускной пункт",
            "парковка", "въезд", "проезд",
            "транспорт", "кпп",
        ],
        "negative": [],
    },
}


# ============================================================
# ВСПОМОГАТЕЛЬНЫЕ ФУНКЦИИ
# ============================================================

def normalize(text: str) -> str:
    """Приводит текст к единому виду."""
    text = str(text or "").lower().replace("ё", "е")
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def split_text(
    text: str,
    chunk_size: int = CHUNK_SIZE,
    overlap: int = CHUNK_OVERLAP,
) -> list[str]:
    """Разбивает текст на фрагменты с перекрытием."""

    text = re.sub(r"\s+", " ", str(text or "")).strip()

    if not text:
        return []

    if len(text) <= chunk_size:
        return [text]

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = end - overlap

    return chunks


def detect_intent(query: str) -> str:
    """Определяет тему пользовательского запроса."""

    normalized_query = normalize(query)

    scores = {}

    for intent, config in INTENTS.items():
        score = 0

        for keyword in config["keywords"]:
            if normalize(keyword) in normalized_query:
                score += 1

        scores[intent] = score

    best_intent = max(scores, key=scores.get)

    if scores[best_intent] == 0:
        return "general"

    return best_intent


def expand_query(query: str, intent: str) -> str:
    """Добавляет тематические слова к запросу."""

    if intent not in INTENTS:
        return query

    extra_words = INTENTS[intent]["boost"]

    return query + " " + " ".join(extra_words)


def is_vehicle_only_document(item: dict[str, Any]) -> bool:
    """
    Проверяет, посвящён ли документ именно автомобильному доступу.

    Важно: документ «Благоустройство Лужников» не исключаем,
    потому что в нём могут находиться сведения о пешеходных проходах.
    """

    title = normalize(item.get("title", ""))

    vehicle_title_markers = [
        "положение о доступе транспортных средств",
        "транспортно-пропускная система",
        "правила проезда автомобилей",
        "правила въезда автомобилей",
    ]

    return any(marker in title for marker in vehicle_title_markers)


# ============================================================
# RAG
# ============================================================

class LocalRAG:

    def __init__(self, index_path: Path = INDEX_PATH):
        self.index_path = Path(index_path)

        self.documents = []
        self.chunks = []

        self.vectorizer = None
        self.matrix = None

    # --------------------------------------------------------
    # ЗАГРУЗКА ДОКУМЕНТОВ
    # --------------------------------------------------------

    def load_documents(self) -> list[dict[str, Any]]:

        if not self.index_path.exists():
            raise FileNotFoundError(
                f"Индекс документов не найден: {self.index_path}"
            )

        with open(self.index_path, "r", encoding="utf-8") as file:
            data = json.load(file)

        if isinstance(data, dict):
            documents = data.get("pages", data.get("documents", []))
        elif isinstance(data, list):
            documents = data
        else:
            raise ValueError("Неизвестный формат page_index.local.json")

        self.documents = documents
        self.chunks = []

        for document_index, document in enumerate(documents):

            text = (
                document.get("text")
                or document.get("content")
                or document.get("page_text")
                or ""
            )

            if not text:
                continue

            for chunk_index, chunk_text in enumerate(split_text(text)):

                self.chunks.append({
                    "id": document.get(
                        "id",
                        f"document-{document_index}"
                    ),
                    "chunk_id": chunk_index,
                    "title": document.get("title", "Без названия"),
                    "url": document.get("url", ""),
                    "page": document.get("page"),
                    "section": document.get("section", ""),
                    "text": chunk_text,
                })

        return self.chunks

    # --------------------------------------------------------
    # ПОСТРОЕНИЕ ИНДЕКСА
    # --------------------------------------------------------

    def build(self) -> dict[str, int]:

        self.load_documents()

        if not self.chunks:
            raise ValueError("В индексе нет текстовых фрагментов.")

        texts = [chunk["text"] for chunk in self.chunks]

        self.vectorizer = TfidfVectorizer(
            lowercase=True,
            ngram_range=(1, 2),
            sublinear_tf=True,
            token_pattern=r"(?u)\b[а-яёa-z0-9-]{2,}\b",
        )

        self.matrix = self.vectorizer.fit_transform(texts)

        return {
            "documents": len(self.documents),
            "chunks": len(self.chunks),
            "features": len(self.vectorizer.get_feature_names_out()),
        }

    # --------------------------------------------------------
    # ПОИСК
    # --------------------------------------------------------

    def search(
        self,
        query: str,
        top_k: int = DEFAULT_TOP_K,
        min_score: float = MIN_SCORE,
    ) -> list[dict[str, Any]]:

        if self.vectorizer is None or self.matrix is None:
            self.build()

        if not query.strip():
            return []

        intent = detect_intent(query)
        expanded_query = expand_query(query, intent)

        query_vector = self.vectorizer.transform([expanded_query])

        similarities = cosine_similarity(
            query_vector,
            self.matrix
        ).flatten()

        results = []

        for index, raw_score in enumerate(similarities):

            item = self.chunks[index]

            score = float(raw_score)
            bonus = 0.0

            document_text = normalize(
                item["title"] + " " + item["text"]
            )

            # Тематические бонусы
            if intent in INTENTS:

                config = INTENTS[intent]

                for keyword in config["boost"]:
                    if normalize(keyword) in document_text:
                        bonus += 0.012

                for keyword in config["negative"]:
                    if normalize(keyword) in document_text:
                        bonus -= 0.025

            # Не выдаём документы, посвящённые только
            # автомобильному доступу, для прогулочных запросов.
            # Документ о благоустройстве сохраняем.
            if intent == "walking" and is_vehicle_only_document(item):
                continue

            final_score = max(0.0, score + bonus)

            if final_score < min_score:
                continue

            results.append({
                **item,
                "score": final_score,
                "raw_score": score,
                "intent": intent,
            })

        # Сначала самые релевантные фрагменты
        results.sort(
            key=lambda item: item["score"],
            reverse=True
        )

        # Убираем повторяющиеся фрагменты одной страницы,
        # оставляя наиболее релевантный.
        unique_results = []
        seen = set()

        for item in results:

            key = item.get("url") or item.get("title")

            if key in seen:
                continue

            seen.add(key)
            unique_results.append(item)

            if len(unique_results) >= top_k:
                break

        return unique_results


# ============================================================
# УДОБНЫЕ ФУНКЦИИ ДЛЯ ДРУГИХ МОДУЛЕЙ
# ============================================================

_rag_instance = None


def get_rag() -> LocalRAG:

    global _rag_instance

    if _rag_instance is None:
        _rag_instance = LocalRAG()
        _rag_instance.build()

    return _rag_instance


def search_documents(
    query: str,
    top_k: int = DEFAULT_TOP_K,
) -> list[dict[str, Any]]:

    rag = get_rag()

    return rag.search(query, top_k=top_k)


# ============================================================
# ЗАПУСК ИЗ КОМАНДНОЙ СТРОКИ
# ============================================================

def main():

    print("Строим локальный RAG-индекс...\n")

    rag = LocalRAG()

    try:
        stats = rag.build()
    except Exception as error:
        print(f"Ошибка построения индекса: {error}")
        return

    print("Индекс построен:")
    print(f"Документов: {stats['documents']}")
    print(f"Фрагментов: {stats['chunks']}")
    print(f"Признаков: {stats['features']}")

    print("\nВведи вопрос. Для выхода напиши exit.\n")

    while True:

        try:
            query = input("Вопрос: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nЗавершение работы.")
            break

        if query.lower() in ("exit", "quit", "выход"):
            break

        if not query:
            continue

        results = rag.search(query, top_k=DEFAULT_TOP_K)

        if not results:
            print("\nНичего подходящего не найдено.\n")
            continue

        print(f"\nТема запроса: {results[0]['intent']}")
        print(f"Найдено результатов: {len(results)}\n")

        for number, item in enumerate(results, start=1):

            print("=" * 70)
            print(
                f"{number}. [{item['score']:.4f}] "
                f"{item['title']}"
            )

            if item.get("page") is not None:
                print(f"Страница: {item['page']}")

            if item.get("section"):
                print(f"Раздел: {item['section']}")

            if item.get("url"):
                print(f"Источник: {item['url']}")

            print("\n" + item["text"][:1500])
            print()

        print("=" * 70 + "\n")


if __name__ == "__main__":
    main()

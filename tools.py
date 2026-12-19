"""Справка о вымышленных курсах и расчёты учебной нагрузки."""

from langchain_core.tools import tool

COURSES = {
    "python": {
        "title": "Python",
        "weeks": 6,
        "hours_per_week": 5,
        "topics": [
            "Типы данных",
            "Условия и циклы",
            "Функции",
            "Коллекции",
            "Работа с файлами",
            "Итоговый проект",
        ],
    },
    "langgraph": {
        "title": "LangGraph",
        "weeks": 4,
        "hours_per_week": 6,
        "topics": [
            "Состояние и узлы",
            "Условные переходы",
            "Инструменты и память",
            "Тестирование агента",
        ],
    },
    "rag": {
        "title": "RAG",
        "weeks": 5,
        "hours_per_week": 4,
        "topics": [
            "Подготовка документов",
            "Эмбеддинги",
            "Векторный поиск",
            "Reranking",
            "Оценка качества",
        ],
    },
}


def course_record(course_id: str) -> dict:
    key = course_id.strip().lower()
    if key not in COURSES:
        return {"error": "Неизвестный курс", "available": list(COURSES)}
    return {"course_id": key, **COURSES[key]}


@tool
def get_course(course_id: str) -> dict:
    """Получить справку о курсе: python, langgraph или rag.

    Возвращает название, длительность в неделях, часов в неделю и темы.
    """
    return course_record(course_id)


@tool
def calculate_hours(weeks: int, hours_per_week: float) -> dict:
    """Вычислить общее число учебных часов по неделям и часам в неделю.

    Используй для расчёта общей нагрузки, когда известны оба параметра.
    """
    if not 1 <= weeks <= 104 or not 0 < hours_per_week <= 168:
        return {"error": "Допустимо 1-104 недели и больше 0, до 168 часов."}
    return {
        "weeks": weeks,
        "hours_per_week": hours_per_week,
        "total_hours": round(weeks * hours_per_week, 2),
    }


@tool
def build_study_plan(course_id: str, days_per_week: int) -> dict:
    """Составить понедельный план курса python, langgraph или rag.

    days_per_week - число учебных дней в неделю от 1 до 7.
    Возвращает темы по неделям и длительность одного занятия.
    """
    record = course_record(course_id)
    if "error" in record:
        return record
    if not 1 <= days_per_week <= 7:
        return {"error": "Число учебных дней должно быть от 1 до 7."}
    return {
        "course": record["title"],
        "days_per_week": days_per_week,
        "minutes_per_day": round(
            record["hours_per_week"] * 60 / days_per_week, 1
        ),
        "plan": [
            {"week": index, "topic": topic}
            for index, topic in enumerate(record["topics"], start=1)
        ],
    }


TOOLS = [get_course, calculate_hours, build_study_plan]

"""Запуск: python -m final_project.chat --thread student-1."""

import argparse

from openai import APIError

from final_project.agent import StudyAgent


def main():
    parser = argparse.ArgumentParser(description="Учебный помощник")
    parser.add_argument("--thread", default="student-1")
    args = parser.parse_args()
    with StudyAgent() as agent:
        print("Курсы: Python, LangGraph, RAG. Выход: /exit")
        while True:
            try:
                question = input("Вы: ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if question == "/exit":
                break
            if not question:
                continue
            try:
                result = agent.ask(question, args.thread)
                print("Агент:", result["answer"])
                print("Трейс:", result["trace_url"])
            except (APIError, ValueError, RuntimeError) as exc:
                print(str(exc))


if __name__ == "__main__":
    main()

"""Агент, постоянная память и трассировка модели и инструментов."""

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from time import perf_counter
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.agents.middleware import wrap_model_call, wrap_tool_call
from langchain_core.messages import AIMessage
from langchain_openai import ChatOpenAI
from langfuse import Langfuse
from langgraph.checkpoint.sqlite import SqliteSaver

from final_project.tools import TOOLS

PROJECT_DIR = Path(__file__).resolve().parent
SYSTEM_PROMPT = (
    "Ты учебный помощник по вымышленным курсам Python, LangGraph и RAG. "
    "Отвечай по-русски кратко, без длинных тире. Справку о курсе получай "
    "через get_course, общий объём часов через calculate_hours, "
    "понедельный план через build_study_plan. Выбирай инструмент по "
    "смыслу вопроса, не выдумывай результаты и параметры. Если параметров "
    "не хватает, сначала проверь историю, затем спроси пользователя. "
    "Необходимые факты для ответа бери из результата инструмента. "
    "На вопросы об истории диалога отвечай по памяти без инструмента. "
    "course_id: python, langgraph, rag. Не утверждай, что эти учебные "
    "данные являются расписанием настоящего учебного заведения."
)


class StudyAgent:
    def __init__(self, data_dir=None, max_model_calls=20):
        load_dotenv(PROJECT_DIR.parent / ".env")
        load_dotenv(PROJECT_DIR / ".env", override=True)
        load_dotenv(Path.cwd() / ".env", override=True)
        required = ("YANDEX_API_KEY", "YANDEX_FOLDER_ID")
        missing = [key for key in required if not os.getenv(key, "").strip()]
        if missing:
            raise ValueError("Добавьте в .env: " + ", ".join(missing))
        for key in ("NO_PROXY", "no_proxy"):
            os.environ[key] = ",".join(
                filter(None, [os.getenv(key, ""), "localhost", "127.0.0.1"])
            )
        self.host = os.getenv("LANGFUSE_HOST", "http://localhost:3100")
        public = os.getenv("LANGFUSE_PUBLIC_KEY", "").strip()
        secret = os.getenv("LANGFUSE_SECRET_KEY", "").strip()
        if not public and not secret and self.host == "http://localhost:3100":
            access_path = (
                PROJECT_DIR.parent / "homework_data/langfuse/local-access.json"
            )
            if access_path.exists():
                access = json.loads(access_path.read_text())
                public = access["public_key"]
                secret = access["secret_key"]
        if not public or not secret:
            raise ValueError("Задайте ключи проекта Langfuse в .env")
        self.project_id = os.getenv("LANGFUSE_PROJECT_ID", "homework-project")
        self.langfuse = Langfuse(
            public_key=public, secret_key=secret, host=self.host
        )
        if not self.langfuse.auth_check():
            self.langfuse.shutdown()
            raise RuntimeError("Langfuse недоступен или ключи не подходят")
        self.data_dir = Path(data_dir or PROJECT_DIR / "data")
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.data_dir / "events.jsonl"
        self.connection = sqlite3.connect(
            self.data_dir / "memory.sqlite", check_same_thread=False
        )
        self.saver = SqliteSaver(self.connection)
        self.calls = 0
        self.tokens = 0
        self.max_model_calls = max_model_calls
        self.lock = RLock()
        self.current = None
        self.trace = None
        self.closed = False
        folder = os.environ["YANDEX_FOLDER_ID"].strip()
        self.model_name = "yandexgpt-5.1"
        model = ChatOpenAI(
            model=f"gpt://{folder}/{self.model_name}",
            api_key=os.environ["YANDEX_API_KEY"].strip(),
            base_url="https://ai.api.cloud.yandex.net/v1",
            default_headers={"OpenAI-Project": folder},
            temperature=0,
            max_tokens=400,
            max_retries=0,
            timeout=60,
            use_responses_api=False,
        )

        @wrap_model_call
        def log_model(request, handler):
            if self.calls >= self.max_model_calls:
                raise RuntimeError("Достигнут лимит вызовов модели")
            messages = [
                {"role": message.type, "content": message.content}
                for message in request.messages
            ]
            if request.system_message:
                messages.insert(
                    0,
                    {"role": "system", "content": request.system_message.text},
                )
            reserve = len(json.dumps(messages).encode()) + 6000
            if self.tokens + reserve > 40_000:
                raise RuntimeError("Достигнут лимит токенов")
            self.calls += 1
            generation = self.trace.generation(
                name="yandex-tool-calling",
                model=self.model_name,
                input=messages,
                model_parameters={"temperature": 0, "max_tokens": 400},
            )
            started = perf_counter()
            self.tokens += reserve
            try:
                response = handler(request)
                usage = {"input": 0, "output": 0}
                outputs = []
                truncated = False
                for message in response.result:
                    if not isinstance(message, AIMessage):
                        continue
                    truncated |= (
                        message.response_metadata.get("finish_reason")
                        == "length"
                    )
                    metadata = message.usage_metadata or {}
                    usage["input"] += metadata.get("input_tokens", 0)
                    usage["output"] += metadata.get("output_tokens", 0)
                    outputs.append(
                        {
                            "content": message.text,
                            "tool_calls": message.tool_calls,
                        }
                    )
                used_tokens = usage["input"] + usage["output"]
                if used_tokens:
                    self.tokens += used_tokens - reserve
                generation.end(
                    output=outputs,
                    usage=usage,
                    level="WARNING" if truncated else "DEFAULT",
                )
                self.log(
                    "model",
                    seconds=round(perf_counter() - started, 3),
                    usage=usage,
                    output=outputs,
                )
            except Exception as exc:
                generation.end(
                    level="ERROR", status_message=type(exc).__name__
                )
                raise
            if truncated:
                raise RuntimeError("Ответ модели обрезан")
            return response

        @wrap_tool_call
        def log_tool(request, handler):
            name = request.tool_call["name"]
            arguments = request.tool_call["args"]
            self.current["tools"].append(name)
            span = self.trace.span(name=name, input=arguments)
            self.log("tool_start", tool=name, arguments=arguments)
            started = perf_counter()
            try:
                result = handler(request)
                output = result.content
                span.end(output=output)
                self.log(
                    "tool_end",
                    tool=name,
                    output=output,
                    seconds=round(perf_counter() - started, 3),
                )
                return result
            except Exception as exc:
                span.end(level="ERROR", status_message=type(exc).__name__)
                self.log("tool_error", tool=name, error=type(exc).__name__)
                raise

        self.graph = create_agent(
            model=model,
            tools=TOOLS,
            system_prompt=SYSTEM_PROMPT,
            checkpointer=self.saver,
            middleware=[log_model, log_tool],
        )

    def log(self, event, **fields):
        row = {
            "time": datetime.now(timezone.utc).isoformat(),
            "event": event,
            "thread_id": self.current["thread_id"],
            "trace_id": self.trace.id,
            **fields,
        }
        with self.log_path.open("a") as stream:
            stream.write(json.dumps(row, ensure_ascii=False) + "\n")
        if event == "tool_start":
            print(f"tool={fields['tool']} args={fields['arguments']}")

    def ask(self, question, thread_id, user_id="student"):
        if self.closed:
            raise RuntimeError("Агент закрыт")
        if not question.strip() or len(question) > 4000:
            raise ValueError("Введите вопрос длиной от 1 до 4000 символов")
        with self.lock:
            self.current = {"thread_id": thread_id, "tools": []}
            self.trace = self.langfuse.trace(
                id=str(uuid4()),
                name="final-project-agent",
                session_id=thread_id,
                user_id=user_id,
                tags=["final-project", "three-tools"],
                input=question,
                metadata={"model": self.model_name},
            )
            self.log("user", question=question)
            started = perf_counter()
            try:
                state = self.graph.invoke(
                    {"messages": [{"role": "user", "content": question}]},
                    config={
                        "configurable": {"thread_id": thread_id},
                        "recursion_limit": 8,
                    },
                )
                answer = (
                    state["messages"][-1]
                    .text.replace(chr(8212), "-")
                    .replace(chr(8211), "-")
                )
                tools = list(self.current["tools"])
                self.trace.update(
                    output=answer,
                    metadata={"model": self.model_name, "tools": tools},
                )
                self.log("answer", answer=answer, tools=tools)
                return {
                    "question": question,
                    "answer": answer,
                    "tools": tools,
                    "thread_id": thread_id,
                    "trace_id": self.trace.id,
                    "trace_url": (
                        f"{self.host}/project/{self.project_id}"
                        f"/traces/{self.trace.id}"
                    ),
                    "seconds": round(perf_counter() - started, 3),
                }
            except Exception as exc:
                self.trace.update(
                    metadata={"error": type(exc).__name__}, output="Ошибка"
                )
                self.log("error", error=type(exc).__name__)
                raise
            finally:
                self.langfuse.flush()

    def close(self):
        if not self.closed:
            self.langfuse.shutdown()
            self.connection.close()
            self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

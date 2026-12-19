"""Проверки учёта токенов без API."""

import tempfile
import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from langchain_core.messages import AIMessage

from final_project.agent import StudyAgent


class AgentTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        directory = stack.enter_context(tempfile.TemporaryDirectory())
        stack.enter_context(
            patch.dict(
                "os.environ",
                {
                    "YANDEX_API_KEY": "test-key",
                    "YANDEX_FOLDER_ID": "test-folder",
                    "LANGFUSE_PUBLIC_KEY": "test-public",
                    "LANGFUSE_SECRET_KEY": "test-secret",
                },
            )
        )
        stack.enter_context(patch("final_project.agent.load_dotenv"))
        stack.enter_context(patch("final_project.agent.Langfuse"))
        stack.enter_context(patch("final_project.agent.ChatOpenAI"))
        factory = stack.enter_context(
            patch("final_project.agent.create_agent")
        )
        self.agent = StudyAgent(data_dir=directory)
        self.addCleanup(self.agent.close)
        self.agent.trace = MagicMock(id="test-trace")
        self.agent.current = {"thread_id": "test", "tools": []}
        self.middleware = factory.call_args.kwargs["middleware"][0]
        self.request = SimpleNamespace(messages=[], system_message=None)

    def response(self, finish="stop", include_usage=True):
        usage = (
            {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15}
            if include_usage
            else None
        )
        return SimpleNamespace(
            result=[
                AIMessage(
                    content="Ответ",
                    usage_metadata=usage,
                    response_metadata={"finish_reason": finish},
                )
            ]
        )

    def test_usage_replaces_reserve(self):
        self.middleware.wrap_model_call(
            self.request, lambda _: self.response()
        )
        self.assertEqual(self.agent.tokens, 15)
        self.assertEqual(self.agent.calls, 1)

    def test_error_keeps_reserve(self):
        def fail(_):
            raise RuntimeError("Ошибка соединения")

        with self.assertRaises(RuntimeError):
            self.middleware.wrap_model_call(self.request, fail)
        self.assertGreater(self.agent.tokens, 0)
        self.assertEqual(self.agent.calls, 1)

    def test_truncated_response_counts_usage(self):
        with self.assertRaisesRegex(RuntimeError, "обрезан"):
            self.middleware.wrap_model_call(
                self.request, lambda _: self.response(finish="length")
            )
        self.assertEqual(self.agent.tokens, 15)

    def test_missing_usage_keeps_reserve(self):
        self.middleware.wrap_model_call(
            self.request, lambda _: self.response(include_usage=False)
        )
        self.assertGreater(self.agent.tokens, 15)

    def test_closed_agent(self):
        self.agent.close()
        with self.assertRaisesRegex(RuntimeError, "закрыт"):
            self.agent.ask("Вопрос", "test")


if __name__ == "__main__":
    unittest.main()

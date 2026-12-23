from unittest.mock import MagicMock, patch

from django.test import SimpleTestCase, override_settings

from rag.services.embeddings import EmbeddingClient
from rag.services.llm import ChatClient, get_runtime_status


class EmbeddingClientTests(SimpleTestCase):
    def test_embed_documents_parses_embeddings(self):
        response = MagicMock()
        response.json.return_value = {
            "data": [
                {"index": 1, "embedding": [0.3, 0.4]},
                {"index": 0, "embedding": [0.1, 0.2]},
            ]
        }
        with patch("rag.services.embeddings.requests.post", return_value=response) as mock_post:
            client = EmbeddingClient(model="embeddinggemma-2", base_url="http://llm:8080")
            result = client.embed_documents(["one", "two"])

        self.assertEqual(result, [[0.1, 0.2], [0.3, 0.4]])
        self.assertEqual(
            mock_post.call_args.kwargs["json"],
            {"model": "embeddinggemma-2", "input": ["one", "two"], "encoding_format": "float"},
        )
        self.assertTrue(mock_post.call_args.args[0].endswith("/v1/embeddings"))

    def test_embed_query_returns_first_embedding(self):
        response = MagicMock()
        response.json.return_value = {"data": [{"index": 0, "embedding": [0.5, 0.6]}]}
        with patch("rag.services.embeddings.requests.post", return_value=response):
            client = EmbeddingClient(model="embeddinggemma-2", base_url="http://llm:8080")
            self.assertEqual(client.embed_query("hello"), [0.5, 0.6])


class ChatClientTests(SimpleTestCase):
    def test_answer_parses_message_content(self):
        response = MagicMock()
        response.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": "42"}}]
        }
        with patch("rag.services.llm.requests.post", return_value=response) as mock_post:
            client = ChatClient(model="FrogNano-4B-2609-Q5_K_M", base_url="http://llm:8080")
            self.assertEqual(client.answer(question="What?", context="ctx"), "42")

        payload = mock_post.call_args.kwargs["json"]
        self.assertEqual(payload["model"], "FrogNano-4B-2609-Q5_K_M")
        self.assertFalse(payload["stream"])
        self.assertEqual(payload["temperature"], 0)
        self.assertIn("ctx", payload["messages"][0]["content"])
        self.assertTrue(mock_post.call_args.args[0].endswith("/v1/chat/completions"))


@override_settings(
    LLM_BASE_URL="http://llm:8080",
    LLM_CHAT_MODEL="FrogNano-4B-2609-Q5_K_M",
    LLM_EMBED_MODEL="embeddinggemma-2",
)
class RuntimeStatusTests(SimpleTestCase):
    def setUp(self):
        import rag.services.llm as llm_module

        llm_module._runtime_cache = {}
        llm_module._runtime_cache_at = 0.0

    def test_runtime_status_reports_reachable_llm(self):
        response = MagicMock()
        with patch("rag.services.llm.requests.get", return_value=response) as mock_get:
            status = get_runtime_status()

        self.assertEqual(
            status,
            {
                "chat_model": "FrogNano-4B-2609-Q5_K_M",
                "embedding_model": "embeddinggemma-2",
                "llm_reachable": True,
            },
        )
        self.assertTrue(mock_get.call_args.args[0].endswith("/health"))

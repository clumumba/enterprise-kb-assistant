import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from langchain_core.documents import Document
from src.rag import RagAgent
from src.split_embed import SplitAndEmbed
from src.vectore import VectorStore


class LatencyChangesTest(unittest.TestCase):
    def test_stream_preserves_sources_and_prompt(self):
        docs = [Document(page_content="Policy text", metadata={"source": "policy.txt", "page": 2})]
        store = Mock()
        store.search.return_value = docs
        llm = Mock()
        llm.stream.return_value = iter(["Hello ", "[S1]"])
        agent = RagAgent(store, llm=llm)
        events = list(agent.stream_answer("question"))
        self.assertEqual(events[0]["sources"][0]["id"], "S1")
        self.assertEqual(events[0]["sources"][0]["page"], 2)
        self.assertEqual("".join(e["text"] for e in events if e["type"] == "token"), "Hello [S1]")
        self.assertEqual(events[-1]["type"], "done")
        self.assertIn("[S1] Source: policy.txt", llm.stream.call_args.args[0])
        store.search.assert_called_once_with("question", k=3)

    def test_empty_retrieval_skips_generation(self):
        store, llm = Mock(), Mock()
        store.search.return_value = []
        events = list(RagAgent(store, llm=llm).stream_answer("question"))
        self.assertEqual(events[0]["sources"], [])
        llm.stream.assert_not_called()

    def test_cache_reuses_embedding_but_searches_each_time(self):
        model = Mock()
        model.embed_query.return_value = [0.1, 0.2]
        with patch("src.vectore.SplitAndEmbed", return_value=SimpleNamespace(model=model)), \
             patch("src.vectore.Chroma") as chroma:
            store = VectorStore(persist_directory="unused")
            store.search("same")
            store.search("same")
            store.search("different")
            self.assertEqual(model.embed_query.call_count, 2)
            self.assertEqual(chroma.return_value.similarity_search_by_vector.call_count, 3)

    def test_split_uses_supplied_documents(self):
        splitter = SplitAndEmbed()
        chunks = splitter.split([Document(page_content="Provided text", metadata={"source": "test"})])
        self.assertEqual(chunks[0].page_content, "Provided text")
        self.assertEqual(chunks[0].metadata["source"], "test")


if __name__ == "__main__":
    unittest.main()

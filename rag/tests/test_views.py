from unittest.mock import MagicMock, patch

from django.core.files.uploadedfile import SimpleUploadedFile
from django.test import SimpleTestCase, TestCase
from django.urls import reverse

from rag.forms import UploadDocumentForm
from rag.models import ChatExchange, Document
from rag.tasks import ingest_document_task


class HomeViewTests(TestCase):
    def test_home_page_renders(self):
        response = self.client.get(reverse("rag:home"))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "<h2>Ask</h2>")
        self.assertContains(response, "<h2>Answers</h2>")
        self.assertContains(response, "<h2>Documents</h2>")

    def test_document_detail_renders(self):
        document = Document.objects.create(title="Demo PDF", source_file="documents/demo.pdf")

        response = self.client.get(reverse("rag:document-detail", kwargs={"pk": document.pk}))

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Demo PDF")

    def test_health_endpoint_returns_runtime_status(self):
        response = self.client.get(reverse("rag:health"))

        self.assertEqual(response.status_code, 200)
        self.assertIn("chat_model", response.json())

    def test_chat_post_creates_exchange_with_citations(self):
        Document.objects.create(
            title="Doc One",
            source_file="documents/doc-one.pdf",
            status=Document.Status.READY,
            pinecone_namespace="ns-one",
        )
        match = MagicMock(
            metadata={
                "document_id": 1,
                "title": "Doc One",
                "page_number": 2,
                "chunk_index": 3,
                "text": "This is the supporting snippet for the answer.",
            },
            score=0.947,
        )

        with (
            patch("rag.views.get_vector_store") as mock_vector_store,
            patch("rag.views.get_chat_client") as mock_chat_client,
        ):
            mock_vector_store.return_value.query.return_value = [match]
            mock_vector_store.return_value.render_context.return_value = "context"
            mock_chat_client.return_value.answer.return_value = "Answer text"

            response = self.client.post(reverse("rag:chat"), {"question": "What is this?"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(ChatExchange.objects.count(), 1)
        exchange = ChatExchange.objects.get()
        self.assertEqual(exchange.answer, "Answer text")
        self.assertEqual(exchange.sources[0]["title"], "Doc One")
        self.assertEqual(exchange.sources[0]["page_number"], 2)
        self.assertEqual(exchange.sources[0]["chunk_index"], 3)
        self.assertEqual(exchange.sources[0]["score"], 0.947)
        self.assertIn("supporting snippet", exchange.sources[0]["snippet"])

    def test_chat_post_queries_all_ready_document_namespaces(self):
        Document.objects.create(
            title="Doc One",
            source_file="documents/doc-one.pdf",
            status=Document.Status.READY,
            pinecone_namespace="ns-one",
        )
        Document.objects.create(
            title="Doc Two",
            source_file="documents/doc-two.pdf",
            status=Document.Status.READY,
            pinecone_namespace="ns-two",
        )
        Document.objects.create(
            title="Doc Three",
            source_file="documents/doc-three.pdf",
            status=Document.Status.READY,
            pinecone_namespace="",
        )

        with (
            patch("rag.views.get_vector_store") as mock_vector_store,
            patch("rag.views.get_chat_client") as mock_chat_client,
        ):
            mock_vector_store.return_value.query.return_value = []
            mock_vector_store.return_value.render_context.return_value = "context"
            mock_chat_client.return_value.answer.return_value = "Answer text"

            response = self.client.post(reverse("rag:chat"), {"question": "What is this?"})

        self.assertEqual(response.status_code, 302)
        mock_vector_store.return_value.query.assert_called_once_with(
            question="What is this?",
            namespaces=["ns-one", "ns-two"],
        )

    def test_chat_post_without_ready_documents_does_not_query(self):
        Document.objects.create(
            title="Pending PDF",
            source_file="documents/pending.pdf",
            status=Document.Status.PENDING,
            pinecone_namespace="ns-pending",
        )

        with (
            patch("rag.views.get_vector_store") as mock_vector_store,
            patch("rag.views.get_chat_client"),
        ):
            response = self.client.post(
                reverse("rag:chat"), {"question": "What is this?"}, follow=True
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "No indexed documents yet")
        self.assertEqual(ChatExchange.objects.count(), 0)
        mock_vector_store.return_value.query.assert_not_called()

    def test_document_detail_post_reindex_queues_task(self):
        document = Document.objects.create(title="Demo PDF", source_file="documents/demo.pdf")

        with patch("rag.views.ingest_document_task") as mock_task:
            response = self.client.post(
                reverse("rag:document-detail", kwargs={"pk": document.pk}),
                {"action": "reindex"},
            )

        self.assertEqual(response.status_code, 302)
        mock_task.delay.assert_called_once_with(document.id)

    def test_home_page_renders_saved_citations(self):
        ChatExchange.objects.create(
            session_key="session-1",
            question="What is in the document?",
            answer="Here is the grounded answer.",
            sources=[
                {
                    "title": "Doc One",
                    "page_number": 4,
                    "chunk_index": 0,
                    "has_chunk_index": True,
                    "score": 0.932,
                    "snippet": "Evidence snippet from the stored answer.",
                }
            ],
        )

        response = self.client.get(reverse("rag:home"))

        self.assertContains(response, "Doc One")
        self.assertContains(response, "Page 4")
        self.assertContains(response, "Chunk 0")
        self.assertContains(response, "Evidence snippet from the stored answer.")

    def test_home_post_clear_answers_removes_recent_feed(self):
        ChatExchange.objects.create(
            session_key="session-1",
            question="First question?",
            answer="First answer.",
        )
        ChatExchange.objects.create(
            session_key="session-2",
            question="Second question?",
            answer="Second answer.",
        )

        response = self.client.post(reverse("rag:home"), {"action": "clear_answers"})

        self.assertEqual(response.status_code, 302)
        self.assertEqual(ChatExchange.objects.count(), 0)

    def test_home_post_invalid_action_rejects_request(self):
        response = self.client.post(reverse("rag:home"), {"action": "nope"}, follow=True)

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Invalid home action")

    def test_document_detail_post_rejects_reindex_while_processing(self):
        document = Document.objects.create(
            title="Demo PDF",
            source_file="documents/demo.pdf",
            status=Document.Status.PROCESSING,
        )

        with patch("rag.views.ingest_document_task") as mock_task:
            response = self.client.post(
                reverse("rag:document-detail", kwargs={"pk": document.pk}),
                {"action": "reindex"},
                follow=True,
            )

        self.assertEqual(response.status_code, 200)
        mock_task.delay.assert_not_called()
        self.assertContains(response, "already processing")

    def test_document_detail_post_delete_requires_confirmation(self):
        document = Document.objects.create(
            title="Demo PDF",
            source_file=SimpleUploadedFile("demo.pdf", b"%PDF-1.4\n"),
            pinecone_namespace="documents",
        )

        with patch("rag.views.delete_document_vectors_task") as mock_delete_task:
            response = self.client.post(
                reverse("rag:document-detail", kwargs={"pk": document.pk}),
                {"action": "delete"},
            )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Yes, delete it")
        self.assertTrue(Document.objects.filter(pk=document.pk).exists())
        mock_delete_task.delay.assert_not_called()

    def test_document_detail_post_confirmed_delete_removes_document_and_queues_cleanup(self):
        document = Document.objects.create(
            title="Demo PDF",
            source_file=SimpleUploadedFile("demo.pdf", b"%PDF-1.4\n"),
            pinecone_namespace="documents",
        )
        vector_id = f"doc-{document.id}-chunk-0"
        document.chunks.create(
            chunk_index=0,
            page_number=1,
            vector_id=vector_id,
            text_preview="chunk preview",
            metadata={},
        )
        document_id = document.id

        with patch("rag.views.delete_document_vectors_task") as mock_delete_task:
            response = self.client.post(
                reverse("rag:document-detail", kwargs={"pk": document.pk}),
                {"action": "delete", "confirm_delete": "1"},
            )

        self.assertEqual(response.status_code, 302)
        self.assertFalse(Document.objects.filter(pk=document_id).exists())
        mock_delete_task.delay.assert_called_once_with(document_id, "documents", [vector_id])

    def test_document_detail_post_invalid_action_rejects_request(self):
        document = Document.objects.create(title="Demo PDF", source_file="documents/demo.pdf")

        response = self.client.post(
            reverse("rag:document-detail", kwargs={"pk": document.pk}),
            {"action": "nope"},
            follow=True,
        )

        self.assertEqual(response.status_code, 200)
        self.assertContains(response, "Invalid document action")

    def test_ingest_task_returns_missing_for_deleted_document(self):
        document = Document.objects.create(title="Demo PDF", source_file="documents/demo.pdf")
        document_id = document.id
        document.delete()

        result = ingest_document_task.run(document_id)

        self.assertEqual(result, {"document_id": document_id, "status": "missing"})

    def test_ingest_without_extractable_text_preserves_existing_chunks(self):
        document = Document.objects.create(
            title="Demo PDF",
            source_file="documents/demo.pdf",
            status=Document.Status.READY,
            chunk_count=1,
            pinecone_namespace="documents",
        )
        document.chunks.create(
            chunk_index=0,
            page_number=1,
            vector_id=f"doc-{document.id}-chunk-0",
            text_preview="old chunk",
            metadata={},
        )

        with (
            patch("rag.tasks.extract_pdf_pages", return_value=[]),
            patch("rag.tasks.get_embedding_client") as mock_embedding_client,
        ):
            result = ingest_document_task.run(document.id)

        self.assertEqual(result["status"], "failed")
        document.refresh_from_db()
        self.assertEqual(document.status, Document.Status.FAILED)
        self.assertEqual(document.chunks.count(), 1)
        mock_embedding_client.assert_not_called()


class UploadDocumentFormTests(SimpleTestCase):
    def test_rejects_non_pdf_header(self):
        form = UploadDocumentForm(
            data={"title": "Fake"},
            files={"pdf": SimpleUploadedFile("fake.pdf", b"not a pdf at all")},
        )

        self.assertFalse(form.is_valid())
        self.assertIn("not a valid PDF", str(form.errors["pdf"]))

    def test_defaults_title_from_filename(self):
        form = UploadDocumentForm(
            data={},
            files={"pdf": SimpleUploadedFile("my-notes.pdf", b"%PDF-1.4\n")},
        )

        self.assertTrue(form.is_valid(), form.errors)
        self.assertEqual(form.cleaned_data["title"], "my-notes")

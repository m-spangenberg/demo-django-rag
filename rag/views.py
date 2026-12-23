from __future__ import annotations

from django.contrib import messages
from django.core.paginator import Paginator
from django.http import JsonResponse
from django.shortcuts import get_object_or_404, redirect, render
from django.urls import reverse
from django.views import View

from .forms import ChatQueryForm, DocumentActionForm, HomeActionForm, UploadDocumentForm
from .models import ChatExchange, Document
from .services.llm import get_chat_client, get_runtime_status
from .services.retrieval import RetrievalMatch, get_vector_store
from .tasks import delete_document_vectors_task, get_document_vector_ids, ingest_document_task

DOCUMENTS_PER_PAGE = 10
ANSWERS_PER_PAGE = 10
CHUNKS_PER_PAGE = 25


def serialize_sources(matches: list[RetrievalMatch]) -> list[dict[str, object]]:
    serialized: list[dict[str, object]] = []
    for match in matches:
        metadata = match.metadata
        text = str(metadata.get("text", "")).strip()
        serialized.append(
            {
                "document_id": metadata.get("document_id"),
                "title": metadata.get("title", "Untitled"),
                "page_number": metadata.get("page_number", "?"),
                "chunk_index": metadata.get("chunk_index"),
                "has_chunk_index": metadata.get("chunk_index") is not None,
                "score": round(match.score, 3),
                "snippet": text[:220],
            }
        )
    return serialized


def _home_context(request, *, upload_form=None, chat_form=None):
    return {
        "documents": Paginator(Document.objects.all(), DOCUMENTS_PER_PAGE).get_page(
            request.GET.get("document_page", 1)
        ),
        "exchanges": Paginator(ChatExchange.objects.all(), ANSWERS_PER_PAGE).get_page(
            request.GET.get("answer_page", 1)
        ),
        "document_count": Document.objects.count(),
        "exchange_count": ChatExchange.objects.count(),
        "upload_form": upload_form or UploadDocumentForm(),
        "chat_form": chat_form or ChatQueryForm(),
        "runtime_status": get_runtime_status(),
    }


def _detail_context(request, document, *, confirm_delete=False):
    return {
        "document": document,
        "chunks": Paginator(document.chunks.all(), CHUNKS_PER_PAGE).get_page(
            request.GET.get("chunk_page", 1)
        ),
        "confirm_delete": confirm_delete,
    }


class HomeView(View):
    template_name = "rag/home.html"

    def get(self, request):
        return render(request, self.template_name, _home_context(request))

    def post(self, request):
        if request.POST.get("action"):
            action_form = HomeActionForm(request.POST)
            if not action_form.is_valid():
                messages.error(request, "Invalid home action.")
                return redirect("rag:home")
            ChatExchange.objects.all().delete()
            messages.success(request, "Recent answers cleared.")
            return redirect("rag:home")

        form = UploadDocumentForm(request.POST, request.FILES)
        if not form.is_valid():
            return render(
                request,
                self.template_name,
                _home_context(request, upload_form=form),
                status=400,
            )
        document = Document.objects.create(
            title=form.cleaned_data["title"],
            source_file=form.cleaned_data["pdf"],
        )
        ingest_document_task.delay(document.id)
        messages.success(request, "Document uploaded and queued for processing.")
        return redirect(reverse("rag:document-detail", kwargs={"pk": document.pk}))


class DocumentDetailView(View):
    template_name = "rag/document_detail.html"

    def get(self, request, pk: int):
        document = get_object_or_404(Document, pk=pk)
        return render(request, self.template_name, _detail_context(request, document))

    def post(self, request, pk: int):
        document = get_object_or_404(Document, pk=pk)
        form = DocumentActionForm(request.POST)
        if not form.is_valid():
            messages.error(request, "Invalid document action.")
            return redirect("rag:document-detail", pk=pk)

        action = form.cleaned_data["action"]
        if action == "reindex":
            if document.status == Document.Status.PROCESSING:
                messages.error(request, "This document is already processing.")
                return redirect("rag:document-detail", pk=pk)
            ingest_document_task.delay(document.id)
            messages.success(request, "Document queued for re-indexing.")
            return redirect("rag:document-detail", pk=pk)

        if not request.POST.get("confirm_delete"):
            return render(
                request,
                self.template_name,
                _detail_context(request, document, confirm_delete=True),
            )

        namespace = document.pinecone_namespace or ""
        document_id = document.id
        vector_ids = get_document_vector_ids(document)
        storage = document.source_file.storage
        source_name = document.source_file.name
        if namespace:
            delete_document_vectors_task.delay(document_id, namespace, vector_ids)
        if source_name:
            storage.delete(source_name)
        document.delete()
        messages.success(request, "Document deleted.")
        return redirect("rag:home")


class ChatView(View):
    def post(self, request):
        form = ChatQueryForm(request.POST)
        if not form.is_valid():
            messages.error(request, "Enter a question before querying the knowledge base.")
            return redirect("rag:home")

        namespaces = list(
            dict.fromkeys(
                Document.objects.filter(status=Document.Status.READY)
                .order_by("uploaded_at")
                .values_list("pinecone_namespace", flat=True)
            )
        )
        namespaces = [namespace for namespace in namespaces if namespace]
        if not namespaces:
            messages.error(
                request,
                "No indexed documents yet. Upload a PDF and wait for it to finish processing.",
            )
            return redirect("rag:home")

        try:
            vector_store = get_vector_store()
            matches = vector_store.query(
                question=form.cleaned_data["question"], namespaces=namespaces
            )
            context_text = vector_store.render_context(matches)
            answer = get_chat_client().answer(
                question=form.cleaned_data["question"], context=context_text
            )
        except Exception as exc:
            messages.error(request, f"Query failed: {exc}")
            return redirect("rag:home")

        if not request.session.session_key:
            request.session.create()
        ChatExchange.objects.create(
            session_key=request.session.session_key,
            question=form.cleaned_data["question"],
            answer=answer,
            sources=serialize_sources(matches),
        )
        return redirect("rag:home")


def document_health(request):
    return JsonResponse(get_runtime_status())

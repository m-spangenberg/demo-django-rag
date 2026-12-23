from pathlib import Path

from django import forms

MAX_PDF_BYTES = 20 * 1024 * 1024


class UploadDocumentForm(forms.Form):
    title = forms.CharField(
        max_length=255,
        required=False,
        widget=forms.TextInput(attrs={"placeholder": "Document title (optional)"}),
    )
    pdf = forms.FileField(help_text="Upload a PDF file for ingestion.")

    def clean_pdf(self):
        pdf = self.cleaned_data["pdf"]
        if not pdf.name.lower().endswith(".pdf"):
            raise forms.ValidationError("Only PDF files are supported.")
        if pdf.size > MAX_PDF_BYTES:
            raise forms.ValidationError("PDF must be 20 MB or smaller.")
        try:
            header = pdf.read(5)
            pdf.seek(0)
        except (OSError, ValueError):
            raise forms.ValidationError("Could not read the uploaded file.")
        if header != b"%PDF-":
            raise forms.ValidationError("The uploaded file is not a valid PDF.")
        return pdf

    def clean(self):
        cleaned_data = super().clean()
        if not cleaned_data.get("title") and cleaned_data.get("pdf"):
            cleaned_data["title"] = Path(cleaned_data["pdf"].name).stem or "Untitled"
        return cleaned_data


class ChatQueryForm(forms.Form):
    question = forms.CharField(
        max_length=1000,
        widget=forms.Textarea(attrs={"rows": 1, "placeholder": "Ask a question about your PDFs"}),
    )


class HomeActionForm(forms.Form):
    action = forms.ChoiceField(
        choices=[("clear_answers", "Clear recent answers")],
    )


class DocumentActionForm(forms.Form):
    action = forms.ChoiceField(
        choices=[("reindex", "Re-index"), ("delete", "Delete")],
    )

import re

from app.config import get_settings
from app.services.chroma.client import get_chroma_client
from app.services.embeddings.generator import get_text_embeddings
from app.models.knowledge_document import KnowledgeDocument
from app.constants.chroma import COLLECTION_NAME

class ChromaService:

    def __init__(self):
        self.settings = get_settings()
        self.client = get_chroma_client()
        self.collection = self.client.get_or_create_collection(name=COLLECTION_NAME)

    def add_document(self, document: KnowledgeDocument):
        """
        Adds a document to the ChromaDB collection.

        Args:
            document (KnowledgeDocument): The document to be added.

        Returns:
            str: A message indicating the result of the operation.
        """
        embedding = get_text_embeddings(document.text)
        self.collection.add(
            documents=[document.text],
            embeddings=[embedding],
            metadatas=[document.metadata],
            ids=[document.id]
        )
        return f"Document {document.id} added successfully."

    def query_chroma(self, query_text: str, n_results: int | None = None):
        """
        Queries the ChromaDB collection for relevant documents based on the provided text.

        Args:
            query_text (str): The text to query against the knowledge base.
            n_results (int): The number of results to return.

        Returns:
            List[KnowledgeDocument]: A list of documents that match the query.
        """
        query_embeddings = get_text_embeddings(query_text)
        results = self.collection.query(
            query_embeddings=[query_embeddings.tolist()],
            n_results=n_results or self.settings.rag_default_results,
        )
        return results

    def build_context(self, query_text: str, n_results: int | None = None) -> list[dict]:
        results = self.query_chroma(query_text=query_text, n_results=n_results)
        documents = results.get("documents", [[]])[0]
        metadatas = results.get("metadatas", [[]])[0]
        distances = results.get("distances", [[]])[0]

        query_terms = {term for term in re.findall(r"\w+", query_text.lower()) if len(term) > 3}
        ranked_documents: list[dict] = []

        for index, document in enumerate(documents):
            metadata = metadatas[index] if index < len(metadatas) else {}
            distance = distances[index] if index < len(distances) else None
            lowered = document.lower()
            rice_bonus = 1 if "arroz" in lowered or "rice" in lowered else 0
            term_bonus = 1 if any(term in lowered for term in query_terms) else 0
            ranked_documents.append(
                {
                    "document": document,
                    "metadata": metadata or {},
                    "distance": distance,
                    "priority": rice_bonus + term_bonus,
                }
            )

        ranked_documents.sort(key=lambda item: (-item["priority"], item["distance"] if item["distance"] is not None else float("inf")))

        unique_documents: list[dict] = []
        seen_documents: set[str] = set()
        for item in ranked_documents:
            document = item["document"]
            if document in seen_documents:
                continue
            seen_documents.add(document)
            unique_documents.append(item)
            if len(unique_documents) >= self.settings.rag_max_context_chunks:
                break

        return unique_documents

chroma_service = ChromaService()

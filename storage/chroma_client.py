# storage/chroma_client.py
from __future__ import annotations
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction
from settings import CHROMA_DIR, EMBEDDING_MODEL, ENTITY_FINDINGS_COLLECTION
from models.findings import Finding as ClinicalFinding


class FindingsStore:
    """
    Wrapper around ChromaDB for clinical finding storage.
    One instance per process — use get_store() factory below.
    """
    def __init__(self):
        self._client = chromadb.PersistentClient(path=str(CHROMA_DIR))
        self._ef = SentenceTransformerEmbeddingFunction(
            model_name=EMBEDDING_MODEL
        )
        self._collection = self._client.get_or_create_collection(
            name=ENTITY_FINDINGS_COLLECTION,
            embedding_function=self._ef,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_finding(self, finding: ClinicalFinding) -> None:
        self._collection.upsert(
            ids=[finding.finding_id],
            documents=[finding.to_chroma_document()],
            metadatas=[finding.to_chroma_metadata()],
        )

    def upsert_findings(self, findings: list[ClinicalFinding]) -> None:
        if not findings:
            return
        self._collection.upsert(
            ids=[f.finding_id for f in findings],
            documents=[f.to_chroma_document() for f in findings],
            metadatas=[f.to_chroma_metadata() for f in findings],
        )

    def get_finding(self, finding_id: str) -> ClinicalFinding | None:
        result = self._collection.get(
            ids=[finding_id],
            include=["metadatas"],
        )
        if not result["ids"]:
            return None
        return ClinicalFinding.from_chroma_metadata(result["metadatas"][0])

    def query_findings(
        self,
        query_text: str,
        patient_id: str,
        n_results: int = 10,
        active_only: bool = True,
    ) -> list[ClinicalFinding]:
        """
        Semantic search scoped to a patient.
        Returns raw ChromaDB results — caller applies re-ranking.
        """
        where: dict = {"patient_id": {"$eq": patient_id}}
        if active_only:
            where["is_active"] = {"$eq": "True"}

        result = self._collection.query(
            query_texts=[query_text],
            n_results=min(n_results, self._collection.count()),
            where=where,
            include=["metadatas", "distances"],
        )

        findings = []
        for meta in result["metadatas"][0]:
            findings.append(ClinicalFinding.from_chroma_metadata(meta))
        return findings

    def get_all_patient_findings(
        self,
        patient_id: str,
        active_only: bool = True,
    ) -> list[ClinicalFinding]:
        where: dict = {"patient_id": {"$eq": patient_id}}
        if active_only:
            where["is_active"] = {"$eq": "True"}

        result = self._collection.get(
            where=where,
            include=["metadatas"],
        )
        return [
            ClinicalFinding.from_chroma_metadata(m)
            for m in result["metadatas"]
        ]

    def update_metadata(self, finding_id: str, updates: dict) -> None:
        """Partial metadata update — only touches specified keys."""
        existing = self.get_finding(finding_id)
        if not existing:
            return
        merged = existing.to_chroma_metadata()
        merged.update(updates)
        self._collection.update(
            ids=[finding_id],
            metadatas=[merged],
        )

    def batch_update_metadata(
        self, updates: list[tuple[str, dict]]
    ) -> None:
        """Updates: list of (finding_id, {key: value}) pairs."""
        for finding_id, patch in updates:
            self.update_metadata(finding_id, patch)

    def soft_delete(self, finding_id: str) -> None:
        self.update_metadata(finding_id, {"is_active": "False"})

    def hard_delete(self, finding_ids: list[str]) -> None:
        if finding_ids:
            self._collection.delete(ids=finding_ids)


_store: FindingsStore | None = None

def get_store() -> FindingsStore:
    global _store
    if _store is None:
        _store = FindingsStore()
    return _store
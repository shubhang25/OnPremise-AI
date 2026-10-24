"""
RakshAI Ingestion Engine - Document & Metadata Schema
Defines strictly typed structures for industrial documents, manuals, and P&ID schematics.
"""

from pydantic import BaseModel, Field


class DocumentMetadata(BaseModel):
    """Metadata fields enabling Attribute-Based Access Control (ABAC) and equipment filtering."""

    doc_id: str = Field(..., description="Unique document hash or identifier")
    source_file: str = Field(
        ..., description="Filename or blueprint sheet ID (e.g., PID-MRPL-VDU-102.pdf)"
    )
    page_number: int = Field(default=1, description="Page or sheet index")
    doc_type: str = Field(
        default="manual", description="manual | schematic | p_and_id | incident_report"
    )
    plant_id: str = Field(
        default="PLANT_01",
        description="Industrial facility identifier (e.g., MRPL_MANGALORE)",
    )
    unit: str = Field(
        default="VDU", description="Refinery or operational unit (e.g., CDU, VDU, FCCU)"
    )
    clearance_level: str = Field(
        default="CONFIDENTIAL", description="RESTRICTED | CONFIDENTIAL | SECRET"
    )
    equipment_tags: list[str] = Field(
        default_factory=list,
        description="Extracted equipment IDs like ['XV-204', 'PRV-101']",
    )


class IngestionChunk(BaseModel):
    """Individual searchable chunk prepared for LanceDB indexing."""

    chunk_id: str
    text_content: str
    metadata: DocumentMetadata
    vector: list[float] | None = None
    sparse_indices: list[int] | None = None
    sparse_values: list[float] | None = None


class SearchResultItem(BaseModel):
    """Standardized retrieval object returned to LangGraph agents."""

    chunk_id: str
    text_content: str
    score: float
    source_file: str
    page_number: int
    unit: str
    clearance_level: str
    equipment_tags: list[str]

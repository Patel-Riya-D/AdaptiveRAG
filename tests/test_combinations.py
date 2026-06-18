from __future__ import annotations

from rag_combo_lab.chunking import chunk_documents
from rag_combo_lab.conversion.converter import convert_document
from rag_combo_lab.extraction import extract_documents


SAMPLE = b"""Project Overview

This document explains the RAG Combo Lab experiment and its evaluation goals.

Introduction

The platform compares several extraction methods against several chunking methods.
It should preserve structure wherever possible.

User Personas

- Researcher who tests retrieval quality.
- Engineer who debugs metadata propagation.

Timeline

Phase one converts documents.
Phase two extracts sections and layout blocks.
Phase three chunks and evaluates retrieval.

Risks and Open Questions

Poor extraction can make every downstream chunk identical.
The pipeline must expose enough debug data to spot this quickly.
"""

SOP_SAMPLE = b"""Created At
2026-06-10

Created By
Operations Team

Version
1.4

Tags
IT, Operations, Monitoring

IT Operations SOP

Objective

The primary objective of this SOP is to define a repeatable operating process for service monitoring.

Scope

This SOP applies to production infrastructure, application monitoring, and incident communication.

Roles & Responsibilities

Level 1 engineers monitor alerts and perform first response triage.
Level 2 engineers investigate recurring issues and coordinate remediation.

Required Tools / Systems

- Monitoring dashboard
- Ticketing system
- Communication channel

Step-by-Step Procedure

Review alerts, validate impact, create an incident ticket, assign an owner, and record actions taken.

Monitoring Requirements

Dashboards must be checked at the start of each shift and alert acknowledgements must be documented.

Escalation Process

Escalate unresolved high-severity incidents to the on-call lead after the defined response window.

Revision History

Revision Date
2026-06-11
Approved By
Operations Manager
"""

RESUME_SAMPLE = b"""Jason Miller

Amazon Associate

Profile
Experienced warehouse associate with strong picking and packing performance.

Details
1515 Pacific Ave
Los Angeles, CA
email@email.com

Employment History
Amazon Warehouse Associate at Amazon, Miami Gardens
January 2021 - July 2022
Performed warehouse laborer duties including packing, picking, and record keeping.

Skills
Cleaning Equipment
Mathematics
Deep Sanitation Practices

Hobbies
Action Cricket, Rugby, Athletics

Education
Associates Degree in Logistics and Supply Chain Fundamentals
Atlanta Technical College
January 2021 - July 2022

Languages
English
Spanish

Courses
Online Graduate Certificate in Warehousing & Supply Chain Management
Warehousing, Operations, and Disposal Course

Achievements
- Decreased error rates during order quality checks.
- Awarded employee of the month.
"""


def test_extraction_methods_are_distinct() -> None:
    conversion = convert_document("sample.txt", SAMPLE)
    methods = ["Whole Text", "Page-wise", "Markdown", "Layout-aware", "Section-wise"]
    outputs = {method: extract_documents(conversion, method, SAMPLE) for method in methods}

    assert len(outputs["Whole Text"]) == 1
    assert len(outputs["Layout-aware"]) > len(outputs["Whole Text"])
    assert len(outputs["Section-wise"]) > 1
    signatures = {
        method: tuple((doc.metadata.get("section"), doc.page_content[:50], tuple(sorted(doc.metadata.keys()))) for doc in docs)
        for method, docs in outputs.items()
    }
    assert len(set(signatures.values())) >= 4


def test_chunking_methods_are_distinct() -> None:
    conversion = convert_document("sample.txt", SAMPLE)
    sections = extract_documents(conversion, "Section-wise", SAMPLE)
    methods = ["Recursive", "Token", "Markdown Header", "Section-wise", "Semantic", "Hierarchical"]
    chunks = {method: chunk_documents(sections, method, chunk_size=180, overlap=20) for method in methods}

    assert all(chunks[method] for method in methods)
    for method, records in chunks.items():
        assert all(record.metadata["chunking_method"] == method for record in records)
        assert all("source_section" in record.metadata for record in records)
        assert all("character_count" in record.metadata for record in records)

    signatures = {
        method: (len(records), tuple(record.text[:80] for record in records[:5]))
        for method, records in chunks.items()
    }
    assert len(set(signatures.values())) >= 4


def test_section_wise_ignores_metadata_noise() -> None:
    conversion = convert_document("sop.txt", SOP_SAMPLE)
    sections = extract_documents(conversion, "Section-wise", SOP_SAMPLE)
    names = [doc.metadata["section"] for doc in sections]

    assert 6 <= len(sections) <= 12
    assert "Objective" in names
    assert "Scope" in names
    assert "Roles & Responsibilities" in names
    assert "Created At" not in names
    assert "Created By" not in names
    assert "Version" not in names
    assert all(len(doc.page_content) > 40 for doc in sections)


def test_required_pipeline_combinations_are_noticeably_different() -> None:
    conversion = convert_document("sop.txt", SOP_SAMPLE)
    combinations = [
        ("Whole Text", "Recursive"),
        ("Whole Text", "Token"),
        ("Page-wise", "Recursive"),
        ("Page-wise", "Semantic"),
        ("Markdown", "Markdown Header"),
        ("Markdown", "Hierarchical"),
        ("Layout-aware", "Hierarchical"),
        ("Section-wise", "Recursive"),
    ]

    signatures = []
    for extraction_method, chunking_method in combinations:
        documents = extract_documents(conversion, extraction_method, SOP_SAMPLE)
        chunks = chunk_documents(documents, chunking_method, chunk_size=220, overlap=30)
        assert documents, (extraction_method, chunking_method)
        assert chunks, (extraction_method, chunking_method)
        signatures.append(
            (
                extraction_method,
                chunking_method,
                len(documents),
                len(chunks),
                tuple(doc.metadata.get("section") for doc in documents[:6]),
                tuple(chunk.text[:80] for chunk in chunks[:4]),
            )
        )

    unique_without_names = {
        (doc_count, chunk_count, sections, chunk_starts)
        for _, _, doc_count, chunk_count, sections, chunk_starts in signatures
    }
    assert len(unique_without_names) >= 7


def test_layout_aware_preserves_resume_sections() -> None:
    conversion = convert_document("resume.txt", RESUME_SAMPLE)
    documents = extract_documents(conversion, "Layout-aware", RESUME_SAMPLE)
    names = [doc.metadata["section"] for doc in documents]

    for expected in ["Profile", "Employment History", "Skills", "Hobbies", "Education", "Languages", "Courses", "Achievements"]:
        assert expected in names
    assert len(documents) >= 8

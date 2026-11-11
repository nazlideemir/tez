#!/usr/bin/env python3
"""Download and prepare the 15-document pilot founder corpus.

The script keeps full transcripts in a private working directory and writes
portable metadata files for review. It performs only minimal text extraction:
DOCX paragraphs are preserved and no paraphrasing or translation is applied.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import unicodedata
import urllib.request
import zipfile
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Iterable
from xml.etree import ElementTree


ACCESS_DATE = "2026-11-11"
USER_AGENT = "Founder-passion-thesis-corpus/0.1 (academic research)"
WORKSPACE = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = WORKSPACE / "data" / "pilot_corpus_v1"


@dataclass(frozen=True)
class DocumentSpec:
    document_id: str
    source_id: str
    dataset_id: str
    source_platform: str
    source_title: str
    source_url: str
    transcript_url: str
    original_filename: str
    local_filename: str
    publication_date: str
    speaker_name: str
    speaker_role: str
    founder_id: str
    company_name: str
    company_id: str
    sector: str
    company_stage: str
    source_type: str
    language: str
    transcript_method: str
    license_type: str
    license_url: str
    citation_text: str
    transcript_type: str
    role_evidence: str
    required_phrase: str
    quality_notes: str


MENDELEY_BR_BASE = "https://data.mendeley.com/public-files/datasets/8nczwvhhgt/files"
MENDELEY_BD_BASE = "https://data.mendeley.com/public-files/datasets/3cn24vdhxh/files"


def mendeley_url(base: str, file_id: str) -> str:
    return f"{base}/{file_id}/file_downloaded"


BR_COMMON = {
    "dataset_id": "10.17632/8nczwvhhgt.1",
    "source_platform": "Mendeley Data",
    "source_title": "Interview Transcripts on AI Adoption, Entrepreneurial Decision-Making, and Risk Mitigation in Brazilian SMEs",
    "source_url": "https://data.mendeley.com/datasets/8nczwvhhgt/1",
    "publication_date": "2026-10-05",
    "source_type": "Semi-structured interview",
    "language": "English (translated from Portuguese)",
    "transcript_method": "Official dataset DOCX; verbatim Portuguese transcript translated to American English",
    "license_type": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "citation_text": "Felipe Liberato de Souza (2026), Interview Transcripts on AI Adoption, Entrepreneurial Decision-Making, and Risk Mitigation in Brazilian SMEs, Mendeley Data, https://doi.org/10.17632/8nczwvhhgt.1, CC BY 4.0.",
    "transcript_type": "Full anonymized translated interview",
    "quality_notes": "Founder role is explicit in the transcript header. Translation effects must be documented in analysis.",
}


BD_COMMON = {
    "dataset_id": "10.17632/3cn24vdhxh.1",
    "source_platform": "Mendeley Data",
    "source_title": "The Tales from Marginalized Rural Indigenous Women Entrepreneurs (MRIWE) in Bangladesh",
    "source_url": "https://data.mendeley.com/datasets/3cn24vdhxh/1",
    "publication_date": "2026-03-02",
    "source_type": "Structured public interview responses",
    "language": "English",
    "transcript_method": "Official dataset DOCX; anonymized English public response file",
    "license_type": "CC BY 4.0",
    "license_url": "https://creativecommons.org/licenses/by/4.0/",
    "citation_text": "Md. Saidur Rahaman (2026), The Tales from Marginalized Rural Indigenous Women Entrepreneurs (MRIWE) in Bangladesh, Mendeley Data, https://doi.org/10.17632/3cn24vdhxh.1, CC BY 4.0.",
    "transcript_type": "Structured anonymized public responses; not the restricted full raw transcript",
    "quality_notes": "Use only the public anonymized response file. Do not claim that it is a full verbatim raw transcript.",
}


DOCUMENTS: tuple[DocumentSpec, ...] = (
    DocumentSpec(
        document_id="BR_AI_F01",
        source_id="MD_BR_AI_F01",
        transcript_url=mendeley_url(MENDELEY_BR_BASE, "c2716367-186b-4bc7-942b-659f44f50335"),
        original_filename="Transcription5.docx",
        local_filename="BR_AI_F01.docx",
        speaker_name="[Name withheld]",
        speaker_role="Co-founder and CMO",
        founder_id="F_BR_AI_01",
        company_name="[Company A]",
        company_id="C_BR_AI_01",
        sector="Financial education and digital consulting",
        company_stage="Small business",
        role_evidence="Transcript header: Co-founder and CMO, Company A.",
        required_phrase="Co-founder and CMO",
        **BR_COMMON,
    ),
    DocumentSpec(
        document_id="BR_AI_F02",
        source_id="MD_BR_AI_F02",
        transcript_url=mendeley_url(MENDELEY_BR_BASE, "a5d522ae-b6b6-49a7-bcc2-cadeb1b1dc13"),
        original_filename="Transcription8.docx",
        local_filename="BR_AI_F02.docx",
        speaker_name="[Participant]",
        speaker_role="Co-founder",
        founder_id="F_BR_AI_02",
        company_name="[Company A]",
        company_id="C_BR_AI_02",
        sector="Growth, CRM and startup investment",
        company_stage="Small business",
        role_evidence="Transcript header: Co-founder of Company A.",
        required_phrase="Co-founder of Company A",
        **BR_COMMON,
    ),
    DocumentSpec(
        document_id="BR_AI_F03",
        source_id="MD_BR_AI_F03",
        transcript_url=mendeley_url(MENDELEY_BR_BASE, "ee4ea1f9-344b-411d-b784-4443826f9331"),
        original_filename="Transcription 9.docx",
        local_filename="BR_AI_F03.docx",
        speaker_name="[Interviewee 1]",
        speaker_role="Co-founder and CEO",
        founder_id="F_BR_AI_03",
        company_name="[Company A]",
        company_id="C_BR_AI_03",
        sector="Health, wellness and performance technology",
        company_stage="Small business",
        role_evidence="Transcript header: Co-founder and CEO, [Company A].",
        required_phrase="Co-founder and CEO",
        **BR_COMMON,
    ),
    DocumentSpec(
        document_id="BR_AI_F04",
        source_id="MD_BR_AI_F04",
        transcript_url=mendeley_url(MENDELEY_BR_BASE, "368d897f-0755-4354-a61c-c2f7d1bb96a4"),
        original_filename="Transcription 10.docx",
        local_filename="BR_AI_F04.docx",
        speaker_name="[Interviewee 2]",
        speaker_role="Founder and CEO",
        founder_id="F_BR_AI_04",
        company_name="[Company B]",
        company_id="C_BR_AI_04",
        sector="Transportation and logistics",
        company_stage="Small business",
        role_evidence="Transcript header: Founder and CEO, [Company B].",
        required_phrase="Founder and CEO",
        **BR_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R01",
        source_id="MD_BD_MRIWE_R01",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "dbef9049-30c8-4fd7-ab58-31f3b8a5abb3"),
        original_filename="Respondent 1.docx",
        local_filename="BD_MRIWE_R01.docx",
        speaker_name="Maria (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_01",
        company_name="Anonymized handloom and weaving business",
        company_id="C_BD_MRIWE_01",
        sector="Handloom and weaving",
        company_stage="Microenterprise",
        role_evidence="Public response: I run a home-based handloom and weaving business.",
        required_phrase="I run a home-based handloom and weaving business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R02",
        source_id="MD_BD_MRIWE_R02",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "76ef1395-096f-4757-b2a3-a4436c4517e4"),
        original_filename="Respondent 2.docx",
        local_filename="BD_MRIWE_R02.docx",
        speaker_name="Carolina (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_02",
        company_name="Anonymized agro-trading business",
        company_id="C_BD_MRIWE_02",
        sector="Agricultural trading",
        company_stage="Microenterprise",
        role_evidence="Public response: I am involved in an agro-based trading business.",
        required_phrase="I am involved in an agro-based trading business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R03",
        source_id="MD_BD_MRIWE_R03",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "decfcb9c-b747-4a24-88a2-4c0645ff7166"),
        original_filename="Respondent 3.docx",
        local_filename="BD_MRIWE_R03.docx",
        speaker_name="Catalina (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_03",
        company_name="Anonymized traditional crafts business",
        company_id="C_BD_MRIWE_03",
        sector="Traditional crafts",
        company_stage="Microenterprise",
        role_evidence="Public response: I am involved in a traditional crafts business.",
        required_phrase="I am involved in a traditional crafts business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R04",
        source_id="MD_BD_MRIWE_R04",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "db8267d4-6335-4a3c-9369-085e6f4b6847"),
        original_filename="Respondent 4.docx",
        local_filename="BD_MRIWE_R04.docx",
        speaker_name="Miriam (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_04",
        company_name="Anonymized food processing business",
        company_id="C_BD_MRIWE_04",
        sector="Food processing",
        company_stage="Microenterprise",
        role_evidence="Public response: I run a home-based food processing business.",
        required_phrase="I run a home-based food processing business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R05",
        source_id="MD_BD_MRIWE_R05",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "133259e8-37c3-4a94-bb7c-981eb410cb26"),
        original_filename="Respondent 5.docx",
        local_filename="BD_MRIWE_R05.docx",
        speaker_name="Isabel (pseudonym)",
        speaker_role="Entrepreneur / registered business owner",
        founder_id="F_BD_MRIWE_05",
        company_name="Anonymized retail trading business",
        company_id="C_BD_MRIWE_05",
        sector="Retail trading",
        company_stage="Microenterprise",
        role_evidence="Public response: I run a micro retail trading business.",
        required_phrase="I run a micro retail trading business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R06",
        source_id="MD_BD_MRIWE_R06",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "dc7a10a1-38ba-493d-970f-11b1bc516dfe"),
        original_filename="Respondent 6.docx",
        local_filename="BD_MRIWE_R06.docx",
        speaker_name="Ana (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_06",
        company_name="Anonymized home-based food business",
        company_id="C_BD_MRIWE_06",
        sector="Food preparation and sales",
        company_stage="Microenterprise",
        role_evidence="Public response: I run a home-based fried fish selling and food preparation business.",
        required_phrase="I run a home-based fried fish selling and food preparation business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R07",
        source_id="MD_BD_MRIWE_R07",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "48253040-d72d-4c52-8a48-117d0d2080de"),
        original_filename="Respondent 7.docx",
        local_filename="BD_MRIWE_R07.docx",
        speaker_name="Diana (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_07",
        company_name="Anonymized community enterprise",
        company_id="C_BD_MRIWE_07",
        sector="Community-produced goods",
        company_stage="Microenterprise",
        role_evidence="Public response: I run a community-based enterprise business.",
        required_phrase="I run a community-based enterprise business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R08",
        source_id="MD_BD_MRIWE_R08",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "adc28b56-67cf-4325-9322-6fc50ea2af2a"),
        original_filename="Respondent 8.docx",
        local_filename="BD_MRIWE_R08.docx",
        speaker_name="Andrea (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_08",
        company_name="Anonymized traditional spiritual-items business",
        company_id="C_BD_MRIWE_08",
        sector="Traditional and cultural products",
        company_stage="Microenterprise",
        role_evidence="Public response: I sell traditional spiritual items, including Tabiz and other cultural products.",
        required_phrase="I sell traditional spiritual items",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R09",
        source_id="MD_BD_MRIWE_R09",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "b053ace4-1a5a-4016-95c4-d9814e19ded0"),
        original_filename="Respondent 9.docx",
        local_filename="BD_MRIWE_R09.docx",
        speaker_name="Gloria (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_09",
        company_name="Anonymized agro-processing business",
        company_id="C_BD_MRIWE_09",
        sector="Agro-processing",
        company_stage="Microenterprise",
        role_evidence="Public response: I am involved in agro-processing business.",
        required_phrase="I am involved in agro-processing business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="BD_MRIWE_R10",
        source_id="MD_BD_MRIWE_R10",
        transcript_url=mendeley_url(MENDELEY_BD_BASE, "b0f90872-64af-438e-9630-60ae5e0e1c25"),
        original_filename="Respondent 10.docx",
        local_filename="BD_MRIWE_R10.docx",
        speaker_name="Laura (pseudonym)",
        speaker_role="Entrepreneur / business owner",
        founder_id="F_BD_MRIWE_10",
        company_name="Anonymized home-based beauty salon",
        company_id="C_BD_MRIWE_10",
        sector="Beauty services",
        company_stage="Microenterprise",
        role_evidence="Public response: I run a home-based beauty salon business.",
        required_phrase="I run a home-based beauty salon business",
        **BD_COMMON,
    ),
    DocumentSpec(
        document_id="ID_GREENHOUSE_01",
        source_id="DV_ID_GREENHOUSE_01",
        dataset_id="10.7910/DVN/JXSHVE",
        source_platform="Harvard Dataverse",
        source_title="Transcript of Interview on Greenhouse Farming Practices and Challenges in East Java, Indonesia (2025)",
        source_url="https://doi.org/10.7910/DVN/JXSHVE",
        transcript_url="https://dataverse.harvard.edu/api/access/datafile/12110807",
        original_filename="Transcript of Interview on Greenhouse Farming Practices and Challenges in East Java, Indonesia (2025).docx",
        local_filename="ID_GREENHOUSE_01.docx",
        publication_date="2025-09-29",
        speaker_name="Anonymized greenhouse entrepreneur",
        speaker_role="Entrepreneur / greenhouse owner-operator",
        founder_id="F_ID_GREENHOUSE_01",
        company_name="Anonymized greenhouse business",
        company_id="C_ID_GREENHOUSE_01",
        sector="Smart farming and greenhouse agriculture",
        company_stage="Small business",
        source_type="Semi-structured interview",
        language="Indonesian",
        transcript_method="Open Harvard Dataverse DOCX; minimally extracted without translation",
        license_type="CC0 1.0",
        license_url="https://creativecommons.org/publicdomain/zero/1.0/",
        citation_text="Mohammad Dika Wijaya and Sahnaz Ubud (2025), Transcript of Interview on Greenhouse Farming Practices and Challenges in East Java, Indonesia (2025), Harvard Dataverse, https://doi.org/10.7910/DVN/JXSHVE, CC0 1.0.",
        transcript_type="Anonymized interview transcript",
        role_evidence="Dataset description identifies the participant as an entrepreneur; transcript title says 'PENGUSAHA GREEN HOUSE'.",
        required_phrase="PENGUSAHA GREEN HOUSE",
        quality_notes="Founder is evidenced as an owner-operator rather than by the literal English title 'founder'. Indonesian text requires a documented language strategy.",
    ),
)


SOURCE_ROWS = (
    {
        "dataset_id": "10.17632/8nczwvhhgt.1",
        "source_platform": "Mendeley Data",
        "source_title": BR_COMMON["source_title"],
        "source_url": BR_COMMON["source_url"],
        "publication_date": BR_COMMON["publication_date"],
        "access_date": ACCESS_DATE,
        "license_type": BR_COMMON["license_type"],
        "license_url": BR_COMMON["license_url"],
        "included_documents": 4,
        "status": "Included",
        "notes": "Only the four files whose headers explicitly say founder or co-founder are included.",
    },
    {
        "dataset_id": "10.17632/3cn24vdhxh.1",
        "source_platform": "Mendeley Data",
        "source_title": BD_COMMON["source_title"],
        "source_url": BD_COMMON["source_url"],
        "publication_date": BD_COMMON["publication_date"],
        "access_date": ACCESS_DATE,
        "license_type": BD_COMMON["license_type"],
        "license_url": BD_COMMON["license_url"],
        "included_documents": 10,
        "status": "Included with limitation",
        "notes": "Public structured anonymized response files are included; restricted full raw transcripts are not downloaded.",
    },
    {
        "dataset_id": "10.7910/DVN/JXSHVE",
        "source_platform": "Harvard Dataverse",
        "source_title": "Transcript of Interview on Greenhouse Farming Practices and Challenges in East Java, Indonesia (2025)",
        "source_url": "https://doi.org/10.7910/DVN/JXSHVE",
        "publication_date": "2025-09-29",
        "access_date": ACCESS_DATE,
        "license_type": "CC0 1.0",
        "license_url": "https://creativecommons.org/publicdomain/zero/1.0/",
        "included_documents": 1,
        "status": "Included",
        "notes": "Indonesian entrepreneur interview. Keep language provenance during preprocessing.",
    },
    {
        "dataset_id": "ECESP_EP06_VYTAL",
        "source_platform": "ECESP",
        "source_title": "Let's Talk - Episode 6: Reusable Packaging",
        "source_url": "https://circulareconomy.europa.eu/platform/en/lets-talk-ecesp-podcast",
        "publication_date": "2025-11-18",
        "access_date": ACCESS_DATE,
        "license_type": "ECESP copyright notice; embedded-media rights need confirmation",
        "license_url": "https://circulareconomy.europa.eu/platform/en/copyright-notice",
        "included_documents": 0,
        "status": "Pending",
        "notes": "Tim Breker is a verified co-founder. Do not add a full transcript until transcript and reuse permission are confirmed.",
    },
)


SOURCE_REGISTRY_FIELDS = [
    "record_type",
    "source_id",
    "source_platform",
    "source_title",
    "source_url",
    "transcript_url",
    "publication_date",
    "access_date",
    "speaker_name",
    "speaker_role",
    "founder_id",
    "company_name",
    "company_id",
    "sector",
    "company_stage",
    "source_type",
    "language",
    "transcript_available",
    "transcript_method",
    "speaker_attributed",
    "founder_verified",
    "license_type",
    "license_url",
    "redistribution_allowed",
    "citation_text",
    "verification_status",
    "verified_by",
    "verification_date",
    "verification_notes",
]


def download(url: str, destination: Path, refresh: bool) -> None:
    if destination.exists() and destination.stat().st_size > 0 and not refresh:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as handle:
        shutil.copyfileobj(response, handle)
    temporary.replace(destination)


def extract_docx_text(path: Path) -> str:
    if not zipfile.is_zipfile(path):
        raise ValueError(f"Downloaded file is not a valid DOCX: {path}")
    with zipfile.ZipFile(path) as archive:
        xml = archive.read("word/document.xml")
    root = ElementTree.fromstring(xml)
    namespace = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    paragraphs: list[str] = []
    for paragraph in root.findall(".//w:p", namespace):
        text = "".join(node.text or "" for node in paragraph.findall(".//w:t", namespace))
        text = unicodedata.normalize("NFKC", text)
        text = re.sub(r"[\t ]+", " ", text).strip()
        if text:
            paragraphs.append(text)
    return "\n\n".join(paragraphs).strip() + "\n"


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_csv(path: Path, fieldnames: list[str], rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def build(output_dir: Path, refresh: bool) -> dict:
    raw_dir = output_dir / "private_raw_transcripts" / "docx"
    text_dir = output_dir / "private_raw_transcripts" / "text"
    metadata_dir = output_dir / "metadata"
    raw_dir.mkdir(parents=True, exist_ok=True)
    text_dir.mkdir(parents=True, exist_ok=True)
    metadata_dir.mkdir(parents=True, exist_ok=True)

    document_rows: list[dict] = []
    registry_rows: list[dict] = []
    manifest_documents: list[dict] = []

    for spec in DOCUMENTS:
        raw_path = raw_dir / spec.local_filename
        text_path = text_dir / f"{spec.document_id}.txt"
        download(spec.transcript_url, raw_path, refresh=refresh)
        text = extract_docx_text(raw_path)
        if spec.required_phrase.casefold() not in text.casefold():
            raise ValueError(
                f"Role evidence phrase not found for {spec.document_id}: {spec.required_phrase!r}"
            )
        text_path.write_text(text, encoding="utf-8")
        raw_sha = sha256(raw_path)
        text_sha = sha256(text_path)
        word_count = len(re.findall(r"\b[\w'-]+\b", text, flags=re.UNICODE))
        char_count = len(text)
        relative_raw = raw_path.relative_to(WORKSPACE).as_posix()
        relative_text = text_path.relative_to(WORKSPACE).as_posix()

        row = {
            "document_id": spec.document_id,
            "source_id": spec.source_id,
            "dataset_id": spec.dataset_id,
            "source_platform": spec.source_platform,
            "original_filename": spec.original_filename,
            "speaker_name": spec.speaker_name,
            "speaker_role": spec.speaker_role,
            "founder_verified": "Pre-screened yes; human confirmation required",
            "language": spec.language,
            "transcript_type": spec.transcript_type,
            "license_type": spec.license_type,
            "publication_date": spec.publication_date,
            "access_date": ACCESS_DATE,
            "raw_path": relative_raw,
            "text_path": relative_text,
            "raw_sha256": raw_sha,
            "text_sha256": text_sha,
            "word_count": word_count,
            "character_count": char_count,
            "inclusion_status": "Included in pilot corpus v1",
            "quality_notes": spec.quality_notes,
            "role_evidence": spec.role_evidence,
            "source_url": spec.source_url,
            "transcript_url": spec.transcript_url,
            "citation_text": spec.citation_text,
        }
        document_rows.append(row)

        registry_rows.append(
            {
                "record_type": "PILOT_CORPUS_V1",
                "source_id": spec.source_id,
                "source_platform": spec.source_platform,
                "source_title": spec.source_title,
                "source_url": spec.source_url,
                "transcript_url": spec.transcript_url,
                "publication_date": spec.publication_date,
                "access_date": ACCESS_DATE,
                "speaker_name": spec.speaker_name,
                "speaker_role": spec.speaker_role,
                "founder_id": spec.founder_id,
                "company_name": spec.company_name,
                "company_id": spec.company_id,
                "sector": spec.sector,
                "company_stage": spec.company_stage,
                "source_type": spec.source_type,
                "language": spec.language,
                "transcript_available": "Yes",
                "transcript_method": spec.transcript_method,
                "speaker_attributed": "Yes",
                "founder_verified": "Pre-screened; human confirmation required",
                "license_type": spec.license_type,
                "license_url": spec.license_url,
                "redistribution_allowed": "License permits reuse; privacy and release review still required",
                "citation_text": spec.citation_text,
                "verification_status": "Downloaded and integrity checked; role needs human sign-off",
                "verified_by": "Codex-assisted pre-screen",
                "verification_date": ACCESS_DATE,
                "verification_notes": f"{spec.role_evidence} {spec.quality_notes}",
            }
        )

        manifest_documents.append(
            {
                **asdict(spec),
                "raw_path": relative_raw,
                "text_path": relative_text,
                "raw_sha256": raw_sha,
                "text_sha256": text_sha,
                "word_count": word_count,
                "character_count": char_count,
            }
        )

    document_fields = list(document_rows[0].keys())
    write_csv(metadata_dir / "corpus_documents.csv", document_fields, document_rows)
    write_csv(metadata_dir / "source_registry.csv", SOURCE_REGISTRY_FIELDS, registry_rows)

    review_rows = [
        {
            "document_id": row["document_id"],
            "source_id": row["source_id"],
            "speaker_role": row["speaker_role"],
            "language": row["language"],
            "role_evidence": row["role_evidence"],
            "human_role_check": "Pending",
            "text_integrity_check": "Pending",
            "include_after_review": "Pending",
            "reviewer_id": "",
            "review_date": "",
            "review_notes": "",
        }
        for row in document_rows
    ]
    write_csv(metadata_dir / "review_queue.csv", list(review_rows[0].keys()), review_rows)
    write_csv(metadata_dir / "sources.csv", list(SOURCE_ROWS[0].keys()), SOURCE_ROWS)

    manifest = {
        "corpus_name": "pilot_corpus_v1",
        "created_on": ACCESS_DATE,
        "document_count": len(document_rows),
        "source_dataset_count": 3,
        "pending_source_count": 1,
        "processing": {
            "download": "Official public file URLs",
            "text_extraction": "DOCX word/document.xml paragraph text",
            "normalization": "Unicode NFKC and repeated horizontal-space collapse only",
            "translation": "No new translation performed",
            "segmentation": "Not yet performed",
            "annotation": "Not yet performed",
        },
        "documents": manifest_documents,
        "sources": SOURCE_ROWS,
    }
    (metadata_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--refresh", action="store_true", help="Download files again.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_dir = args.output_dir.resolve()
    manifest = build(output_dir=output_dir, refresh=args.refresh)
    print(f"Pilot corpus ready: {manifest['document_count']} documents")
    print(f"Corpus directory: {output_dir}")
    print(f"Manifest: {output_dir / 'metadata' / 'manifest.json'}")


if __name__ == "__main__":
    main()

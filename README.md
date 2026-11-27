# Thesis NLP Data Preparation Tools

This repository contains the code used to download entrepreneur interview data, extract the text, and separate founder or entrepreneur responses for the thesis project.

The research focuses on:

- Invention Passion (IP)
- Growth Orientation (GO)
- Circular Economy Orientation (CE_O)

The current code does not automatically assign IP, GO, or CE_O labels. It downloads the source documents and prepares founder responses for human review and annotation.

## Clone the repository

run:

```bash
git clone https://github.com/nazlideemir/tez.git
cd tez
```

## Create a Python environment

Python 3 is required.

On macOS or Linux:

```bash
python3 -m venv .venv
source .venv/bin/activate
```

On Windows:

```bash
python -m venv .venv
.venv\Scripts\activate
```

The environment is active when `(.venv)` appears at the beginning of the terminal line.

## 1. Download the pilot corpus

Run:

```bash
python3 corpus_tools/build_pilot_corpus.py
```

On Windows, if `python3` is not available, use:

```bash
python corpus_tools/build_pilot_corpus.py
```

This command downloads:

- 4 Brazilian founder or co-founder interviews
- 10 anonymized public response files from entrepreneurs in Bangladesh
- 1 interview with an Indonesian greenhouse entrepreneur

A total of 15 documents should be downloaded.

The files are saved under:

```text
data/pilot_corpus_v1/
```

Original DOCX files:

```text
data/pilot_corpus_v1/private_raw_transcripts/docx/
```

Extracted text files:

```text
data/pilot_corpus_v1/private_raw_transcripts/text/
```

Source and licence metadata:

```text
data/pilot_corpus_v1/metadata/
```

A successful run should display:

```text
Pilot corpus ready: 15 documents
```

## 2. Extract founder responses

After downloading the corpus, run:

```bash
python3 corpus_tools/extract_founder_responses.py
```

On Windows:

```bash
python corpus_tools/extract_founder_responses.py
```

The script uses three source-specific extraction methods:

- Timestamps and speaker labels for the Brazilian interviews
- Sequential numbered responses from 1 to 33 for the Bangladesh files
- Alternating question and answer paragraphs for the Indonesian interview

A successful run should display:

```text
Founder responses ready: 424
Response words: 11741
Human review: Pending
```

## 3. Generated data files

The main CSV file containing the extracted founder responses:

```text
data/pilot_corpus_v1/processed/founder_responses_v1.csv
```

The same records in JSON format:

```text
data/pilot_corpus_v1/processed/founder_responses_v1.json
```

Extraction report:

```text
data/pilot_corpus_v1/processed/extraction_report.json
```

The CSV file should contain 424 founder or entrepreneur responses.

## Open the CSV file in Excel

Open the following file with Microsoft Excel:

```text
data/pilot_corpus_v1/processed/founder_responses_v1.csv
```

Then select:

```text
File → Save As → Excel Workbook (.xlsx)
```

The file can be saved as:

```text
founder_responses_review_v1.xlsx
```

This produces an Excel file containing the same 424 extracted responses. Special formatting, summary sheets, and dropdown menus can be added separately.

## Important columns

- `response_id`: Unique identifier for each response
- `document_id`: Identifier of the source interview
- `question_context`: The preceding question or available section context
- `founder_text`: The founder or entrepreneur response
- `auto_flags`: Automatically generated warnings
- `human_speaker_check`: Human verification of the speaker
- `human_text_check`: Human verification of extraction quality
- `keep_for_annotation`: Decision about inclusion in annotation
- `review_notes`: Notes entered during human review

The human-review columns initially contain `Pending`.

## Expected results

| Check | Expected value |
|---|---:|
| Documents | 15 |
| Founder or entrepreneur responses | 424 |
| Words in extracted responses | 11,741 |
| Brazilian responses | 82 |
| Bangladesh responses | 330 |
| Indonesian responses | 12 |
| Short-response warnings | 4 |

If these numbers are different, the downloaded source files and extraction process should be checked.

## Data privacy

The following directories must not be uploaded to GitHub:

```text
data/
outputs/
.artifact_build/
```

Raw interview files and generated research data should remain on the local computer.

Be especially careful before running:

```bash
git add .
```

Only the source code should be committed to GitHub.

## Pull project updates

When new changes are added to the repository, run:

```bash
git pull
```

The data-preparation commands can then be run again.

## Startup Interviews annotation and modeling baseline

The `research_pipeline/` directory adds a separate workflow for the pinned
English Hugging Face `startup-interviews` dataset. It creates a human
annotation CSV for Invention Passion, Growth Orientation, and Circular Economy
Orientation, then provides a grouped TF-IDF + linear SVM baseline after labels
have been reviewed. It does not generate research labels automatically.

Read [research_pipeline/README_TR.md](research_pipeline/README_TR.md) for setup,
annotation, license, and dataset-suitability notes. The dataset is
CC-BY-NC-2.0 and should be treated as a pilot resource: its speakers are not
all verified founders. Raw data and model outputs remain excluded from Git.

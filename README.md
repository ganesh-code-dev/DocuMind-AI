# DocuMind AI

DocuMind AI is an intelligent document retrieval and question-answering application built with a classical Vector Space Model (VSM). Users upload PDF or TXT files, ask questions in natural language, and receive concise answers grounded in the original document passages.

The system is intentionally transparent: it uses TF-IDF and cosine similarity for retrieval and extractive answer selection rather than embeddings, an LLM API, or an external AI service.

## Problem statement

Important information is often distributed across resumes, reports, notes, and other documents. Manually searching those files is slow, and opaque generative answers can make it difficult to verify where an answer came from.

DocuMind AI addresses this problem by indexing uploaded documents locally, ranking the passages most similar to a question, and displaying the source filename, chunk, and similarity score alongside the answer.

## Project objectives

- Build a practical document search and question-answering workflow.
- Demonstrate TF-IDF, the Vector Space Model, and cosine similarity in a working application.
- Preserve source text so that answers remain traceable and verifiable.
- Support multiple PDF and TXT documents in one indexed workspace.
- Handle invalid, empty, unsupported, and unreadable documents without crashing the application.
- Provide a responsive Streamlit interface with upload status, ranked source details, chat history, and light/dark themes.
- Keep the project easy to install, test, and extend.

## Features

- Upload multiple PDF and TXT documents.
- Extract text from PDFs with `pypdf` and read UTF-8 TXT files.
- Split documents into source-aware overlapping chunks.
- Normalize and tokenize text while preserving useful technical terms such as `tf-idf`, `scikit-learn`, `numpy.ndarray`, `c++`, and `python3`.
- Remove stop words with a deterministic built-in fallback when the NLTK stop-word corpus is unavailable.
- Build a TF-IDF document-term matrix with scikit-learn.
- Rank passages with cosine similarity and return deterministic top-k results.
- Apply a configurable similarity threshold before presenting an answer.
- Select concise extracts from original passages without generating unsupported facts.
- Display source filenames, chunk indexes, and similarity scores.
- Preserve session state across uploads, questions, reruns, theme changes, and session clearing.
- Record document-processing errors while continuing to process valid files.
- Test the loader, preprocessing, chunking, retriever, answer extraction, agent workflow, and Streamlit state behavior.

## Technologies used

| Technology | Purpose |
| --- | --- |
| Python | Application and retrieval pipeline |
| Streamlit | Interactive web interface |
| scikit-learn | TF-IDF vectorization and cosine similarity |
| pypdf | PDF text extraction |
| NLTK | Regex tokenization and optional stop-word data |
| NumPy | Numerical dependency used by the retrieval stack |
| unittest | Standard-library test framework |

## System architecture and workflow

### High-level architecture

The project is organized into a Streamlit presentation layer and a reusable document-processing package:

- `app.py` manages the user interface, uploads, session state, themes, chat history, and response rendering.
- `documind_ai/document_loader.py` loads PDF and TXT content and reports clear project-specific errors.
- `documind_ai/chunker.py` creates overlapping, source-aware passages.
- `documind_ai/text_preprocessor.py` normalizes and tokenizes searchable text.
- `documind_ai/retriever.py` builds the TF-IDF index and ranks passages.
- `documind_ai/answer_extractor.py` selects a concise extract from the original passage.
- `documind_ai/ai_agent.py` coordinates ingestion, indexing, querying, thresholding, and response construction.
- `documind_ai/models.py` defines the shared document, chunk, and retrieval-result data models.

### End-to-end workflow

```text
PDF/TXT uploads
      |
      v
load_document()
      |
      v
split_into_chunks()
      |----------------------> Preserve original chunks for display
      v
preprocess_text()
      |
      v
VectorSpaceRetriever.fit()
      |----------------------> Build the TF-IDF document-term matrix
      v
User question
      |
      v
Preprocess the question with the same rules
      |
      v
Transform query with the fitted vocabulary
      |
      v
Calculate cosine similarity and rank passages
      |
      v
Keep the top 3 results that meet the similarity threshold
      |
      v
Extract concise original-text passages
      |
      v
AgentResponse rendered with sources and scores
```

The default agent configuration uses 120-word chunks with 20 words of overlap, returns at most three relevant passages, and uses a similarity threshold of `0.05`. These values can be changed when constructing `DocuMindAgent`.

### Project structure

```text
DocuMind-AI/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── documind_ai/
│   ├── __init__.py
│   ├── models.py
│   ├── document_loader.py
│   ├── text_preprocessor.py
│   ├── chunker.py
│   ├── retriever.py
│   ├── answer_extractor.py
│   └── ai_agent.py
└── tests/
    ├── __init__.py
    ├── test_scaffold.py
    ├── test_document_loader.py
    ├── test_text_preprocessor.py
    ├── test_chunker.py
    ├── test_retriever.py
    ├── test_answer_extractor.py
    ├── test_ai_agent.py
    └── test_app.py
```

## Retrieval concepts

### TF-IDF

TF-IDF represents a document or passage as a weighted vector of terms.

- **Term frequency (TF)** measures how often a term occurs in a passage.
- **Inverse document frequency (IDF)** reduces the weight of terms that appear in many passages and emphasizes terms that help distinguish one passage from another.
- A common smoothed IDF form is:

  `IDF(t) = log((1 + N) / (1 + df(t))) + 1`

  where `N` is the number of indexed passages and `df(t)` is the number of passages containing term `t`.

The product of TF and IDF gives each term a weight. In this project, scikit-learn's `TfidfVectorizer` learns the vocabulary and creates one sparse TF-IDF vector per processed chunk.

### Vector Space Model

The Vector Space Model represents each document chunk as a point, or vector, in a multidimensional space. Each dimension corresponds to a term in the learned vocabulary, and the coordinate value is that term's TF-IDF weight.

The user's question is converted into a vector using the same vocabulary. This makes the question and document chunks comparable in the same space.

### Cosine similarity

Cosine similarity measures the angle between two vectors:

`cosine_similarity(q, d) = (q · d) / (||q|| ||d||)`

A value near `1` means the vectors point in similar directions and share important terms. A value near `0` means little or no overlap. DocuMind AI ranks chunks by this score, using original chunk order to break ties deterministically.

### Extractive answers and grounding

The retriever searches preprocessed text, but the displayed response uses the corresponding original chunk. The answer extractor chooses a matching sentence or a bounded word window from that original text. It does not invent or paraphrase facts. If no result reaches the configured threshold, the application reports that the uploaded documents do not contain sufficient information.

## Installation

### Windows PowerShell

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If PowerShell blocks activation for the current user, use the environment's Python executable directly or adjust the execution policy according to your local machine's security policy.

### macOS or Linux

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The repository does not require an LLM key or API credential to run the retrieval pipeline.

## How to run the application

From the project root, with the virtual environment activated:

```bash
streamlit run app.py
```

Then open the local URL shown by Streamlit, upload one or more PDF/TXT files, and ask a question about their contents.

The application accepts PDF and TXT uploads only. Uploaded content is processed in the active Streamlit session and is not part of the repository.

## How to run tests

Run the complete test suite from the project root:

```bash
python -m unittest discover -s tests -p "test_*.py" -v
```

The tests use temporary files and in-memory uploads where possible, so no private documents are needed to exercise the application.

## Limitations

- Retrieval is lexical: synonyms and semantically equivalent wording may not match unless they share useful terms.
- TF-IDF quality depends on document length, chunk size, preprocessing, and vocabulary overlap.
- PDF extraction quality depends on how text is encoded in the source PDF; scanned/image-only PDFs require OCR, which is not included.
- Only PDF and TXT files are supported.
- The system is designed for a local session and does not provide authentication, multi-user storage, or persistent indexes.
- The answer is extractive and may not combine information across passages into a synthesized explanation.
- The NLTK stop-word corpus is optional; the built-in fallback is intentionally small.
- No ranking evaluation dataset or production monitoring is included yet.

## Future improvements

- Add OCR support for scanned PDFs.
- Add configurable chunking, weighting, and threshold controls in the interface.
- Add semantic retrieval as an optional second-stage ranker while retaining source citations.
- Add support for DOCX and other common document formats.
- Persist indexes safely for larger document collections.
- Add user authentication, access controls, and encrypted storage for multi-user deployments.
- Add retrieval-quality metrics and a curated evaluation dataset.
- Add exportable answer reports with source references.
- Add deployment configuration and automated CI checks.

## Privacy and repository hygiene

Do not commit uploaded CVs, private documents, personal information, credentials, API keys, passwords, or environment secrets. The repository's `.gitignore` excludes virtual environments, caches, secret files, common credential formats, private/upload directories, and common document formats. Review `git status` and `git diff --cached` before every commit.

## License

No license file is included yet. Add a license before distributing the project publicly.

## Application Screenshots

### 1. Home Page
![DocuMind AI Home](screenshots/01-home.png)

### 2. Document Upload
![Document Upload](screenshots/02-document-upload.png)

### 3. Question and Answer
![Question Answer](screenshots/03-question-answer.png)

### 4. Source Details
![Source Details](screenshots/04-source-details.png)

### 5. Insufficient Information
![Insufficient Information](screenshots/05-no-information.png)


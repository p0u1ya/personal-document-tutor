# 📚 Personal Document Tutor

A Persian-language Streamlit app that turns your PDF books and lecture notes into a personal tutor. Upload one or more PDFs and the app lets you summarize each document, generate flashcards, take graded multiple-choice quizzes with progress tracking, and chat with your documents.

## Features

- **Multi-PDF upload** — process several PDF files in one session; pages are extracted with `pypdf` and tagged with file name and page number.
- **Per-file and overall summaries** — creates a Persian summary for each document, then combines them into a single overall summary.
- **Flashcards** — generates 10, 15, or 20 Persian question/answer flashcards from the study material.
- **Multiple-choice quiz** — generates 5 or 10 Persian MCQs, grades your answers, and shows explanations.
- **Progress tracking** — stores every quiz attempt, displays last/best/average scores in the sidebar, and charts progress over time.
- **Context-aware Q&A** — chat with your documents using a FAISS vector store and a history-aware retrieval chain.
- **Session-based state** — documents are indexed in memory only; re-uploading the same files reuses the existing index.

## Tech Stack

- [Streamlit](https://streamlit.io/) — web UI
- [LangChain](https://python.langchain.com/) — summarization, RAG, flashcards, and quiz chains
- [NVIDIA AI Endpoints](https://build.nvidia.com/) — chat and embedding models
- [FAISS](https://github.com/facebookresearch/faiss) — in-memory vector store
- [pypdf](https://pypdf.readthedocs.io/) — PDF text extraction
- [pandas](https://pandas.pydata.org/) — progress table and chart

## Prerequisites

- Python 3.10 or newer
- An NVIDIA API key (get one at [build.nvidia.com](https://build.nvidia.com/))
- One or more text-based PDF files (scanned/image-only PDFs have no extractable text)

## Installation

```bash
git clone https://github.com/p0u1ya/personal-document-tutor.git
cd personal-document-tutor

python -m venv .venv

# Windows
.venv\Scripts\activate

# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Configuration

Copy `.env.example` to `.env` and fill in your key:

```bash
# Windows
copy .env.example .env

# macOS / Linux
cp .env.example .env
```

| Variable | Required | Description |
| --- | --- | --- |
| `NVIDIA_API_KEY` | Yes | NVIDIA API key used by the chat and embedding models. |

> **Security note:** `.env` is listed in `.gitignore`. Never commit real API keys to GitHub.

## Run the App

```bash
streamlit run app.py
```

Then open the URL printed in the terminal (usually <http://localhost:8501>).

## Usage

1. Upload one or more PDF files in the sidebar.
2. Click **پردازش اسناد** (*Process documents*) and wait for the text extraction and indexing to finish.
3. Use the tabs:
   - **📝 خلاصه** (*Summary*) — click **ساخت خلاصه‌ها** to summarize each document and produce an overall summary.
   - **🃏 فلش‌کارت** (*Flashcards*) — choose the number of cards and click **ساخت فلش‌کارت‌ها**; click a card to reveal the answer.
   - **🧪 آزمون** (*Quiz*) — choose 5 or 10 questions, click **ساخت آزمون**, submit your answers, and track attempts in the progress table and chart.
   - **💬 پرسش و پاسخ** (*Q&A*) — ask questions grounded in the uploaded documents.

## Project Structure

```text
personal-document-tutor/
├── app.py              # Streamlit application (UI + LangChain pipelines)
├── requirements.txt    # Python dependencies
├── .env.example        # Environment variable template
├── .gitignore
├── LICENSE
└── README.md
```

## How It Works

1. `process_files` extracts text from each PDF page, splits it into overlapping 1000-character chunks, tags each chunk with its source file and page, and embeds the chunks into a FAISS vector store.
2. Summaries use a stuff chain for short documents and map-reduce for longer ones. A combined summary is generated from the per-file summaries.
3. Flashcards and quizzes are generated from the overall summary, per-file summaries, or raw chunks (whichever is available), asking the model for strict JSON and validating the output.
4. The Q&A chain rewrites follow-up questions using chat history, retrieves the top 4 relevant chunks, and answers in Persian using only the retrieved context.

## Notes & Limitations

- Documents live only in the Streamlit session; there is no database or persistent storage.
- Image-only/scanned PDFs without a text layer cannot be indexed.
- The quiz uses the summary as context when available, so generating summaries first can improve results.
- Embeddings and chat completions are produced by NVIDIA-hosted models (`minimaxai/minimax-m3.1-flash` and `nvidia/nemotron-3.5-embed-1b`).
- Progress history is kept across document sets within the same browser session.

## License

This project is licensed under the MIT License — see [LICENSE](LICENSE) for details.

# CM5 Technical Documentation Assistant

The CM5 Technical Documentation Assistant is a Streamlit application for
asking grounded questions about the Raspberry Pi Compute Module 5 datasheet.
It extracts text, tables, and figures from the PDF, indexes that content for
retrieval, and uses LangGraph to classify requests, search datasheet evidence,
generate answers, pause for human review when required, and persist
conversations and checkpoints.

The application is evidence-focused: answers are intended to use retrieved
datasheet content rather than general model knowledge. It also surfaces
source pages, structured tables, and original figure images when available.

## What the Application Provides

- Grounded question answering for the 38-page CM5 datasheet
- Semantic and keyword hybrid retrieval
- Text, table, table-row, page, section, figure, and complete-knowledge searches
- Display of complete extracted tables and original figure images
- Persistent conversations in PostgreSQL
- Persistent LangGraph workflow checkpoints in PostgreSQL
- Human review of evidence that is marked `needs_review`
- Conversation follow-up resolution
- Replay and fork operations for saved checkpoints
- Prompt-injection, evidence, answer-length, role, and electrical-safety guardrails

## Repository Structure

```text
CM5_Technical_Documentation_Assistant/
|-- app.py                         Streamlit application entry point
|-- app/
|   |-- agent.py                   LangGraph workflow and agent orchestration
|   |-- agent_backup.py            Earlier agent implementation retained for reference
|   |-- config.py                  Environment and storage path configuration
|   |-- database.py                PostgreSQL connection and table initialization
|   |-- frontend.py                Streamlit UI, chat, review, and checkpoint views
|   |-- guardrails.py              Input, evidence, answer, and safety checks
|   |-- ingestion.py               PDF metadata, text, table, and figure extraction
|   |-- memory.py                  Conversations, reviews, and checkpoint persistence
|   |-- retrieval.py               ChromaDB indexing and hybrid search
|   |-- state.py                   LangGraph AgentState definition
|   `-- tools.py                   LangChain tools exposed to the agent
|-- data/
|   `-- cm5_datasheet.pdf          Source datasheet
|-- storage/
|   |-- ingestion/
|   |   |-- ingestion_data.json    Extracted and normalized datasheet content
|   |   `-- ingestion_manifest.json Ingestion summary and document metadata
|   |-- ingestion_metadata.json    Legacy/secondary ingestion metadata
|   |-- figures/                   Extracted and rendered figures
|   `-- chroma/                    Persistent ChromaDB data
|-- tests/
|   `-- test_guardrails.py         Guardrail unit tests
|-- .env.example                   Environment-variable template
|-- .gitignore
`-- requirements.txt               Python dependencies
```

Generated storage directories and virtual environments are intentionally excluded
by `.gitignore`.

## Technology Stack

- **Python**: application and data-processing runtime
- **Streamlit**: browser UI
- **LangChain / LangGraph**: LLM orchestration and stateful workflow
- **OpenRouter**: OpenAI-compatible LLM API gateway
- **ChromaDB**: persistent local vector database
- **Sentence Transformers**: `all-MiniLM-L6-v2` embedding model
- **BM25**: `rank_bm25` keyword search
- **PostgreSQL**: conversations, human reviews, and LangGraph checkpoints
- **PyMuPDF / pdfplumber / Camelot**: PDF text, image, and table extraction

## Working Flow

### 1. Datasheet ingestion

The ingestion pipeline reads `data/cm5_datasheet.pdf` and runs nine stages:

1. Extract PDF metadata and calculate its SHA-256 checksum.
2. Extract text page by page.
3. Detect numbered sections and headings.
4. Split text into searchable chunks of approximately 1,200 characters with
   150-character overlap.
5. Extract structured tables with page-specific status and row information.
6. Detect figure captions.
7. Render original figure regions.
8. Extract embedded images.
9. Validate and save the complete result.

The generated ingestion files are:

- `storage/ingestion/ingestion_data.json`
- `storage/ingestion/ingestion_manifest.json`

The current manifest reports 38 pages, 106 text chunks, 39 detected tables,
5 figures, 4 embedded images, and 11 tables marked `needs_review`.

### 2. Knowledge indexing

The retrieval module reads the ingestion JSON and creates one ChromaDB
collection named `cm5_knowledge`. Records are prepared for:

- Datasheet text
- Tables
- Figure metadata and captions
- Combined knowledge

Semantic and keyword searches are fused with reciprocal-rank fusion:

- Semantic weight: `0.6`
- Keyword/BM25 weight: `0.4`
- RRF constant: `60`

The index is stored under `storage/chroma` and can be rebuilt without the
Streamlit UI being restarted.

### 3. Request handling

When a user sends a chat message:

1. The question is checked for length and invalid characters.
2. Common prompt-injection phrases are rejected heuristically.
3. Follow-up references such as “this table” or “that figure” are resolved
   from earlier assistant evidence.
4. The LLM classifies the request as one of:
   `technical_question`, `table_lookup`, `figure_lookup`, `comparison`,
   `calculation`, `clarification`, or `general`.
5. A relevant subset of datasheet tools is selected.
6. LangGraph executes retrieval and evaluates the evidence.
7. Insufficient evidence can trigger a bounded retry.
8. Evidence marked for manual review can trigger a human-review interrupt.
9. The final answer is generated only from non-excluded evidence.

### 4. Persistent conversations

PostgreSQL stores:

- Conversations and their owning user ID
- User and assistant messages
- Evidence JSON attached to assistant messages
- Pending and resolved human-review requests
- LangGraph checkpoints and workflow state

The default application user is `default_user`. The UI does not currently
provide authentication or multiple login identities.

### 5. Human review

If retrieved evidence is marked `needs_review` and is not already
human-verified, the workflow pauses at a LangGraph interrupt.

The Human Review tab allows the reviewer to select:

- `approved`: marks the evidence as verified and permits it in the answer
- `rejected`: excludes the evidence from the answer
- `changes_requested`: excludes the evidence and records the requested feedback

The review decision is saved in PostgreSQL and resumes the paused graph.

### 6. Checkpoint replay and forks

The Developer / Checkpoints tab lists LangGraph checkpoints for the current
user's conversations.

- **Replay** reruns the recorded user request in a new conversation.
- **Fork** creates a new conversation from the selected checkpoint's history.
  The source thread is not overwritten.

## Setup

### Requirements

- Windows
- Python 3.12 or another Python version compatible with the dependencies
- PostgreSQL
- An OpenRouter API key
- Internet access for the OpenRouter API and the first embedding-model setup

### 1. Create the environment

From the project directory:

```powershell
py -3.12 -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If script execution is disabled in PowerShell:

```powershell
.\\.venv\\Scripts\\activate.bat
```

### 2. Configure PostgreSQL

Create a database, for example:

```sql
CREATE DATABASE cm5_assistant;
```

PostgreSQL 13 or newer is recommended because the application uses
`gen_random_uuid()` for IDs.

Copy the environment template:

```powershell
Copy-Item .env.example .env
```

Set at least:

```dotenv
APP_ENV=development

DB_HOST=localhost
DB_PORT=5432
DB_NAME=cm5_assistant
DB_USER=postgres
DB_PASSWORD=your_postgres_password

CHROMA_PATH=storage/chroma
PDF_PATH=data/cm5_datasheet.pdf

OPENROUTER_API_KEY=your_openrouter_api_key
OPENROUTER_MODEL=your_openrouter_model

MAX_RETRIEVAL_RETRIES=2
```

Do not commit `.env`; it is excluded by `.gitignore`. Replace example passwords
and API keys locally.

### 3. Verify PostgreSQL

You can verify the configured connection with:

```powershell
python -c "from app.database import test_connection; print(test_connection())"
```

### 4. Run ingestion

Run the ingestion pipeline once, or after replacing the source PDF:

```powershell
python -m app.ingestion
```

This regenerates JSON and figure assets under `storage`.

### 5. Build or refresh the vector index

```powershell
python -c "from app.retrieval import index_knowledge_base; print(index_knowledge_base())"
```

To recreate the collection and remove all existing collection records:

```powershell
python -c "from app.retrieval import index_knowledge_base; print(index_knowledge_base(reset=True))"
```

Use `reset=True` only when a clean rebuild is intentional.

### 6. Start the application

```powershell
streamlit run app.py
```

The app normally opens on `http://localhost:8501`. On startup, `app.py`
initializes database tables before rendering the Streamlit interface.

## Environment Variables

| Variable | Default | Purpose |
|---|---|---|
| `APP_ENV` | `development` | Application environment label |
| `DB_HOST` | `localhost` | PostgreSQL host |
| `DB_PORT` | `5432` | PostgreSQL port |
| `DB_NAME` | `cm5_assistant` | PostgreSQL database |
| `DB_USER` | `postgres` | PostgreSQL user |
| `DB_PASSWORD` | None | PostgreSQL password |
| `CHROMA_PATH` | `storage/chroma` | Persistent ChromaDB directory |
| `PDF_PATH` | `data/cm5_datasheet.pdf` | Source datasheet |
| `OPENROUTER_API_KEY` | None | OpenRouter API key |
| `OPENROUTER_MODEL` | None | OpenRouter model identifier |
| `MAX_RETRIEVAL_RETRIES` | `2` | Maximum extra retrieval pass |

## Agent Tools

The agent exposes these datasheet tools:

| Tool | Purpose |
|---|---|
| `search_datasheet_text` | Search technical text chunks |
| `search_datasheet_tables` | Find tables by title, number, or content |
| `get_complete_datasheet_table` | Retrieve every row and column |
| `search_datasheet_table_rows` | Find matching rows in structured tables |
| `search_datasheet_figures` | Match a request to datasheet figures |
| `get_original_datasheet_figure` | Retrieve original figure metadata and image |
| `search_datasheet_page` | Retrieve indexed records for a one-based page |
| `search_datasheet_section` | Search within named section metadata |
| `search_all_datasheet_knowledge` | Search text, tables, and figure knowledge together |

## LangGraph State

`AgentState` in `app/state.py` contains:

- Conversation and user information
- Original and resolved questions
- Request intent and selected tools
- Tool results and activity log
- Retrieved evidence and sufficiency status
- Structured tables, matching rows, and figures
- Retrieval retry count
- Human-review status and decision
- Replay/fork execution metadata
- Final answer and error state

The graph routes as follows:

```text
classify
  |-- general or clarification --> generate
  `-- other intents --> agent
                         |-- tool call --> tools --> evaluate
                         `-- no tool call --> evaluate

evaluate
  |-- needs human review --> human_review --> generate
  |-- insufficient evidence and retries remain --> agent
  `-- otherwise --> generate --> END
```

## Database Schema

The application creates these tables if they do not exist:

### `conversations`

- `conversation_id` UUID
- `title`
- `details` JSONB containing the user ID
- `created_at`
- `updated_at`

### `messages`

- `message_id`
- `conversation_id`
- `role`
- `content`
- `evidence` JSONB
- `created_at`

### `human_reviews`

- `review_id` UUID
- `conversation_id`
- `review_type`
- `status`
- `request_data` JSONB
- `decision_data` JSONB
- `created_at`
- `resolved_at`

LangGraph's `PostgresSaver` adds its own checkpoint tables. `get_checkpointer()`
calls `setup()` automatically.

## Testing

Run the guardrail test suite:

```powershell
pytest -q
```

The included tests cover question validation, prompt-injection detection,
retrieval-query validation, evidence validation, review filtering, answer
validation, electrical-warning behavior, and message roles.

## Example Questions

```text
What are the CM5 interfaces?
Show the GPIO alternative function table.
What is pin 29?
Find Figure 1.
Compare the Wi-Fi and Bluetooth disable signals.
What is the rated USB-C voltage?
```

For tables and figures, include table or figure numbers when known. The system
will request evidence and display structured or image content when it is
available.

## Troubleshooting

### Missing OpenRouter configuration

Set both `OPENROUTER_API_KEY` and `OPENROUTER_MODEL`. The application raises
explicit configuration errors if either is missing.

### PostgreSQL connection failure

Verify `DB_HOST`, `DB_PORT`, `DB_NAME`, `DB_USER`, and `DB_PASSWORD`, and
confirm that PostgreSQL is accepting TCP connections.

### Ingestion data is missing

Run:

```powershell
python -m app.ingestion
```

Confirm that `data/cm5_datasheet.pdf` exists and that `PDF_PATH` is correct.

### ChromaDB has no search results

Build or rebuild the index:

```powershell
python -c "from app.retrieval import index_knowledge_base; print(index_knowledge_base())"
```

For index statistics:

```powershell
python -c "from app.retrieval import get_index_statistics; print(get_index_statistics())"
```

### A table or figure is missing

Ingestion status may mark extracted data as needing review. Missing original
assets can indicate a PDF extraction limitation. Check the ingestion manifest
and the relevant warning or extraction-status fields before treating a result
as complete.

### Conversation is paused

Open the **Human Review** tab and resolve the pending review. The workflow
blocks another question in that conversation until the interrupt is resolved.

## Safety and Accuracy Notes

- Prompt-injection detection is heuristic, not a complete security boundary.
- The assistant must explicitly state when datasheet information was not found.
- Evidence with `needs_review` is not assumed to be final without human review.
- Evidence marked `excluded_from_answer` is not used in final answer generation.
- Electrical answers receive an added verification/safety caution when relevant
  terms are detected.
- Generated answers should still be checked against the source datasheet for
  critical engineering decisions.
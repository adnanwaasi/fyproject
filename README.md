# fyproject

AI-powered code synthesis pipeline (final-year project) that generates, tests and self-repairs Python programs from natural language descriptions. A local LLM served by Ollama turns a prompt into a structured spec, writes code, generates test cases, runs them, diagnoses failures and repairs the code until the tests pass or an acceptance threshold is met. It can be used from the command line or through a FastAPI backend with a React web UI that streams progress over SSE.

## How it works

Given a prompt such as *"generate fibonacci series for n terms"*, `pipeline.py` runs:

1. **Prompt processing** (`prompt_processor.py`): extracts a structured problem specification (inputs, outputs, constraints, edge cases).
2. **Code generation** (`code_generator.py`): produces a Python file via Ollama and writes it to the output directory.
3. **Test generation** (`test_case_generator.py`): creates test cases (JSON) from the spec.
4. **Test execution** (`test_execution_verify.py`): runs each test by importing the generated module and calling it, or as a CLI subprocess (10 s timeout per test), and verifies outputs.
5. **Error analysis** (`error_analyser.py`): asks the LLM for root causes of failing tests.
6. **Self-repair** (`repair_prompt.py`): rewrites the code to fix the identified issues. `memory.py` keeps every code version with its score so the pipeline can roll back if a repair makes things worse.

The loop repeats until all tests pass, the pass rate reaches the acceptance threshold (default 85%), or the maximum number of repair iterations (default 2) is reached.

## Tech stack

- **Backend / pipeline:** Python, LangChain (`langchain-core`, `langchain-ollama`), Ollama, Pydantic v2, FastAPI, Uvicorn
- **Frontend:** React 18, Vite 5, Tailwind CSS, lucide-react
- **Default model:** `gemma4:e4b` via a local Ollama server

## Project structure

```
.
├── pipeline.py               # orchestrates the full generate -> test -> repair loop (CLI entry point)
├── prompt_processor.py       # natural language -> problem specification
├── code_generator.py         # spec -> Python code file
├── test_case_generator.py    # spec -> test cases
├── test_execution_verify.py  # runs tests against generated code
├── error_analyser.py         # LLM analysis of failing tests
├── repair_prompt.py          # LLM code repair
├── memory.py                 # version history and rollback
├── backend/app.py            # FastAPI app (jobs, sync, SSE streaming)
├── frontend/                 # React + Vite web UI
│   └── scripts/              # Playwright scripts used to capture report figures
├── projectpics/              # screenshots and charts used in the project report
└── requirements.txt
```

## Setup

Prerequisites: Python 3.10+, Node.js (for the frontend), and [Ollama](https://ollama.com) running locally with the model pulled:

```bash
ollama pull gemma4:e4b
pip install -r requirements.txt
```

Frontend:

```bash
cd frontend
npm install
```

## Usage

### CLI

```bash
python pipeline.py "generate fibonacci series for n terms"
```

Generated code is written to `real/`. Running without arguments prompts for the description interactively.

### API backend

```bash
python -m uvicorn backend.app:app --reload --port 8000
```

### Web UI

With the backend running on port 8000:

```bash
cd frontend
npm run dev     # http://localhost:5173
```

The UI submits prompts to `/api/generate/stream`, shows live pipeline progress, and lists and cancels jobs.

## API endpoints

| Method | Path | Description |
|---|---|---|
| GET | `/` | API name and version |
| POST | `/api/generate` | Submit an async job, returns a job ID |
| POST | `/api/generate/sync` | Run the pipeline and wait for the result |
| POST | `/api/generate/stream` | Run the pipeline and stream progress as Server-Sent Events |
| GET | `/api/jobs/{job_id}` | Job status and result |
| GET | `/api/jobs` | Paginated job list |
| POST | `/api/jobs/{job_id}/cancel` | Cancel a job |
| DELETE | `/api/jobs/{job_id}` | Delete a job |
| GET | `/api/health` | Health check |
| GET | `/api/metrics` | Job metrics |

Generate request body fields: `prompt` (required), `max_iterations` (default 2, 1-10), `acceptance_threshold` (default 0.85), `model` (default `gemma4:e4b`), `output_dir` (default `real`, must stay inside the output base).

The generate endpoints are rate-limited to 10 requests per minute per client IP, and pipeline runs time out after 300 seconds. CORS allows `localhost:3000` and `localhost:5173`.

## Configuration

Environment variables (backend):

- `CODE_SYNTH_API_KEY`: if set, protected endpoints require a matching `X-API-Key` header
- `CODE_SYNTH_OUTPUT_BASE`: base directory for generated code (default `real`)

## Limitations

- Jobs and rate-limit state are kept in memory and are lost on restart.
- Generated code is executed locally on the host (imported or run as a subprocess) without sandboxing; only run it in a trusted environment.
- The web UI hard-codes the API base as `http://localhost:8000`.
- The Playwright capture scripts in `frontend/scripts/` contain machine-specific absolute paths.

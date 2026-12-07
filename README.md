# Ridgeline Quote Desk

A LangGraph agent that reads incoming RFQs (emails, PDFs, Excel sheets and photos), extracts the requested line items and matches each one to a Ridgeline part number. Anything a person must check is flagged for review instead of guessed.

## Repository

**GitHub:** https://github.com/juanpajedrez/fullstack-fde-data-ml

```
src/fullstack_fde_data_ml/
├── agent/        # final graph (intake -> extraction -> validation -> output), JSON writer, langgraph dev entry
├── extraction/   # 4 reader tools (@tool) + extraction graph
├── validation/   # catalog lookups, validation tools + validation graph
├── prompts/      # system prompts, one module per LLM node
├── schemas/      # RFQOutput / RFQLine (Pydantic)
├── config.py     # settings from .env
└── llm.py        # chat model factory
notebooks/        # 01 structured output, 02 extraction / validation tutorials, 03 final agent, 04 evaluation
outputs/          # one <rfq_id>.json per RFQ
evaluation/       # results.json
langgraph.json    # graphs served by `langgraph dev`
```

## How to Run

**1. Setup**
```bash
uv sync
cp .env.example .env        # fill in OPENAI_API_KEY (and LangSmith keys for tracing)
```
Settings in `.env`:
- `LLM_MODEL`: the chat model, as `provider:model` (default `openai:gpt-6-luna`).
- `RFQ_USE_OCR`: `true` runs OCR on images; `false` writes the photo RFQ as a stub.
- `RFQ_OCR_ENGINE`: `doctr` or `tesseract`. Tesseract must be on PATH, or set `TESSERACT_CMD`.

**2. Process every RFQ.** Run `notebooks/03_final_agent.ipynb`. It writes one `outputs/<rfq_id>.json` per file in `data/rfqs/`.

**3. Score the results.** Run `notebooks/04_evaluation.ipynb`. It writes `evaluation/results.json`.

**4. Try one RFQ interactively** in LangGraph Studio:
```bash
uv run langgraph dev
```
Open the Studio UI at https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024, pick **rfq_agent** and send a message naming a file in `data/rfqs/`:
```
Please quote the RFQ in rfq_01_email.txt
```
You can also paste `{"file_name": "rfq_03_tricounty.xlsx"}` as the graph input. The reply summarizes the lines, and the full JSON is in the `final_output` state key. The same works over the HTTP API (docs at http://127.0.0.1:2024/docs):
```bash
curl -s http://127.0.0.1:2024/runs/wait -H "Content-Type: application/json" -d '{
  "assistant_id": "rfq_agent",
  "input": {"messages": [{"role": "user", "content": "Please quote the RFQ in rfq_01_email.txt"}]}
}'
```

## Approach

```
START -> intake_node -> extraction -> (any lines?) -> validation -> output_node -> END
                             |                          ^
                             +--------------------------+   (nothing read: stub)
```

**Output schema.** `RFQOutput` / `RFQLine` (Pydantic, modeled on `data/answer_key/`). Each line has: line, as_written, quantity, unit, part number, match_method, confidence, needs_review, flags and note. A flagged line always has `needs_review: true`.

**Extraction** (`extraction_node` <-> `extraction_tool_node`). The LLM is bound to four `@tool` readers plus `RFQOutput` as a final-answer tool (`tool_choice="any"`). It calls the reader for the file type and gets the raw text back. It ends the loop by calling `RFQOutput` with what it extracted.
- `read_text_file`: emails and forwarded chains.
- `read_pdf_file`: Unstructured `partition_pdf`, with table cells regrouped into rows.
- `read_excel_file`: every sheet, one line per row, column positions kept.
- `read_image_file`: OCR with **doctr** (`fast_base` + `crnn_vgg16_bn`) or **tesseract** (Unstructured, `ocr_only`).

Extraction only structures what the customer wrote. It fills in a part number only when the customer gave a Ridgeline (RL) number. It flags context it cannot know, such as "same as last order".

**Validation** (`catalog_match_node` -> `validation_node` <-> `validation_tool_node`).
- **Deterministic first:** `catalog_match_node` resolves written RL numbers and competitor numbers in `cross_reference.csv`. It follows discontinued -> replacement links, sets the catalog unit and resolves the customer from `customers.csv`.
- **LLM for the rest:** only the lines still unresolved go to the LLM. It searches `products.csv` by description and decides each line: matched, ambiguous (`needs_human_review`) or `not_carried`. Every part number it proposes is re-checked against the catalog.

**Final agent.** `intake_node` finds the file named in the message (or the `file_name` input) and resets state. Extraction and validation run as subgraphs connected through `rfq_output` and `raw_text`. `output_node` builds the submission JSON: `ridgeline_part_number` on each line, or a single `stub` line when nothing could be read (the photo while OCR is off).

## Evaluation

`notebooks/04_evaluation.ipynb` compares `outputs/` with `data/answer_key/` and writes `evaluation/results.json`. Only rfq_01 to rfq_03 have an answer key, and the pipeline itself never reads it.

| Metric | Score |
|---|---|
| Extraction accuracy | 1.0 |
| Match precision (confidence >= 0.8) | 1.0 |
| Match recall (confidence >= 0.8) | 1.0 |
| Customer id / quantity / unit / part / method / flags accuracy | 1.0 |

Recall falls at stricter thresholds: 0.94 at 0.85-0.9 and 0.59 at 0.95. Confidence is set lower on purpose for:
- cross-references with a note (0.8)
- description matches (at most 0.9)
- lines whose unit was corrected (-0.05)

`rfq_05` and `rfq_06` have no answer key and were run as they are. `rfq_04` (the photo) is a stub while OCR is off.

## Production

```mermaid
flowchart LR
    inbox["RFQ inbox<br/>email / PDF / Excel / photo"] --> api["LangGraph server<br/>rfq_agent"]
    api --> ext["extraction<br/>reader tools + OCR"]
    ext --> val["validation<br/>catalog match + LLM"]
    catalog[("Catalog, cross-reference<br/>and customer data")] --> val
    val --> out["RFQ JSON"]
    out -->|needs_review = false| quote["Quote draft"]
    out -->|needs_review = true| review["Human review queue"]
    review --> quote
    api -.-> ckpt[("Postgres checkpointer")]
    api -.-> trace["LangSmith tracing"]
```

- **Serving:** `langgraph.json` already exposes `rfq_agent` and `rfq_extraction`. `langgraph dev` is an in-memory development server. For production, build the same config with `langgraph build` or deploy it to LangSmith Deployment, with a persistent checkpointer (`langgraph-checkpoint-postgres` is already a dependency).
- **Human review:** every line with `needs_review: true` (flags, low confidence, stubs) should go to a review queue before a quote is sent. The `note` field says why.
- **Observability:** LangSmith tracing is configured through the `LANGSMITH_*` variables in `.env`, so each run's tool calls and LLM decisions can be inspected.
- **Model and OCR:** the model is one `.env` setting (`LLM_MODEL`), and OCR can be switched on with `RFQ_USE_OCR=true` (doctr) so photos are processed instead of stubbed.
- **Catalog data:** products, cross-references and customers are loaded from CSV into memory. In production they would come from the live catalog and customer systems.

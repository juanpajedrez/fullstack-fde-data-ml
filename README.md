# Ridgeline Quote Desk
## Repository
## How to Run

### All RFQs -> `outputs/`
Run `notebooks/03_final_agent.ipynb`: it writes one `outputs/<rfq_id>.json` per file in `data/rfqs/`.

### LangGraph dev server (Studio)
```bash
uv run langgraph dev        # or: .venv/Scripts/langgraph dev
```
`langgraph.json` serves two graphs: `rfq_agent` (the full pipeline) and `rfq_extraction` (extraction only). Studio opens at the URL printed in the terminal.

In Studio, pick **rfq_agent** and send a chat message that names one of the files in `data/rfqs/`:

```
Please quote the RFQ in rfq_01_email.txt
```

Or paste this as the graph input (the file name alone is enough):

```json
{"file_name": "rfq_03_tricounty.xlsx"}
```

The reply message summarizes the lines; the full JSON is in the `final_output` state key. The same works over the HTTP API:

```bash
curl -s http://127.0.0.1:2024/runs/wait -H "Content-Type: application/json" -d '{
  "assistant_id": "rfq_agent",
  "input": {"messages": [{"role": "user", "content": "Please quote the RFQ in rfq_01_email.txt"}]}
}'
```

## Approach

### Output Schema is consisted
* `BaseModel` -> `RFQOutput` based on the answer_key folder -> `.with_structured_output()`

### Extraction node
* Extraction_node -> Set of extraction tools -> read `.txt`, `.xslx`, `pdf`, `.png` images as well. -> `UnstructuredPDFLoader`
    * OCR case -> Tesseract option `ocr_only` -> Doctr option too

### Validation Node
* Validation_Node -> Set of validation tools -> red the `cross_reference.csv`, `customer.csv`, and `products.csv` and retrieveL
    * Cross match reference any part numbers, customers, and products based on the previous extracted text

### Construct the final agent
* Link all of the nodes, anbd perform tests on all different rfqs to make sure they work.


## Evaluation
## Production
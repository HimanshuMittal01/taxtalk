# taxtalk

A retrieval-augmented assistant that drafts replies for Indian GST litigation. It looks up the most relevant
legal text in a local vector database and asks a locally hosted open-weights LLM to answer using only that context,
naming the source it relied on.

> **Status: 2023 prototype.** An experiment in whether a small local model plus retrieval can give grounded
> answers on tax law. It is not maintained and is not legal advice.

## How it works

1. **Knowledge base.** `updatekb.py` loads two collections into [Weaviate](https://weaviate.io/): GST `Circular`s
   and `Article`s of the Constitution of India. Text is embedded with the
   `multi-qa-MiniLM-L6-cos-v1` sentence-transformer, served by Weaviate's `text2vec-transformers` module.
2. **Retrieval.** `taxtalk/ask.py` runs a near-text search for the question and builds a context block from the
   top match (name and description).
3. **Generation.** `taxtalk/model.py` loads a GPTQ-quantised model
   (`TheBloke/Mistral-7B-OpenOrca-GPTQ` by default) with `transformers`. The prompt tells the model to answer only
   from the context, cite the source, and say it does not know when the context is missing.

```
question ──> Weaviate near-text search ──> context ──> Mistral-7B (GPTQ) ──> answer with source
```

## Requirements

- Python 3
- Docker with the NVIDIA container toolkit (the embedding service runs on GPU)
- A CUDA GPU that can hold the 7B GPTQ model

## Install

```bash
git clone https://github.com/HimanshuMittal01/taxtalk.git
cd taxtalk
pip install -r requirements.txt
docker compose up -d          # starts Weaviate on localhost:8080 and the embedding service
```

## Usage

Build the knowledge base. The source files are not shipped with the repo, so put your own under `input/`:

- `input/circulars.json`: `{"active_circulars": [{"id", "description", "date"}, ...]}`
- `input/articles.json`: `{"constitution_of_india": [{"id", "name", "part", "description"}, ...]}`

```bash
python updatekb.py            # recreates the Circular and Article collections from scratch
python main.py "Is GST payable on export of services?"   # prints the answer, also saved to output/output.txt
```

Pass `--model <hugging-face-name>` to try another model; any chat-template model that `transformers` can load
with `device_map="auto"` should work. `--output <path>` changes where the answer is saved, and
`python main.py --help` lists every option.

## Project layout

| Path | Purpose |
|---|---|
| `main.py` | Command-line entry point: load the model, answer one question, save the answer |
| `updatekb.py` | Rebuild the Weaviate collections from the JSON files in `input/` |
| `taxtalk/ask.py` | Retrieval, context building and the prompt |
| `taxtalk/model.py` | Tokenizer and model loading |
| `docker-compose.yml` | Weaviate 1.21 plus the sentence-transformers inference container |

## Known limits

- Only the single best match is used as context, so questions that span several provisions are answered poorly.
- Retrieval searches `Article`s only; the `Circular` collection is loaded but not yet queried.
- There is no evaluation set, so answer quality has only been checked by hand.

## License

MIT. See [LICENSE](LICENSE).

# Multi-Language LLM QA Benchmark

## What Is This?

A benchmarking framework that evaluates how well different LLMs answer questions in multiple languages (Amharic, English). It sends the same questions to each model, compares answers against ground truth, and exports scored results as CSV.

Models can run via **OpenRouter** (cloud API) or **HuggingFace** (local GPU). Adding new models or datasets requires editing a few lines at the top of the script.

## How It Works

1. **Load questions** — QA samples (question + context + expected answer) are read from dataset JSON files
2. **Send to model** — Each question is sent with a concise-answer prompt (1-5 words)
3. **Score answer** — The model's response is compared against the ground truth using 5 metrics
4. **Export results** — Scores are appended to CSV after each model×dataset pair (no data lost on crash)
5. **Next model** — Repeat for all models and datasets

Models are tested sequentially. Every model gets the same questions, so comparisons are fair.

## What It Measures

| Metric | Scale | What it tells you |
|--------|-------|-------------------|
| **F1** | 0.0 – 1.0 | Token overlap between prediction and reference (higher is better). An F1 of 0.80 means strong word-level match. |
| **EM (Exact Match)** | 0 or 1 | 1 only if the answer matches exactly after normalization. Strictest metric. |
| **chrF++** | 0.0 – 1.0 | Character + word n-gram overlap. Good for morphologically rich languages like Amharic (higher is better). |
| **CER (Character Error Rate)** | 0.0+ | Character-level edit distance normalized by reference length (lower is better, 0 = perfect). |
| **NED (Normalized Edit Distance)** | 0.0 – 1.0 | Edit distance normalized by max length (lower is better, 0 = perfect). |

## Models Evaluated

| Model | Provider ID |
|-------|------------|
| Qwen 2.5 7B Instruct | `qwen/qwen-2.5-7b-instruct` |
| Mistral Small 24B | `mistralai/mistral-small-24b-instruct-2501` |
| Llama 3 8B Instruct | `meta-llama/llama-3-8b-instruct` |
| Gemma 2 9B IT | `google/gemma-2-9b-it` |
| Gemma 4 26B A4B | `google/gemma-4-26b-a4b-it` |

To add a model, add its ID to the `MODELS` list in `llm_eval.py`.

## Test Datasets

| Dataset | Language | Samples | Description |
|---------|----------|---------|-------------|
| AmQA | Amharic | 59 | Amharic QA covering geography, history, culture, agriculture |
| SQuAD | English | 10 | English QA from SQuAD (geography, science, history) |

To add a dataset, create a JSON file in `data/benchmarks/<lang>/qa/` and add an entry to the `DATASETS` list.

## Setup

```bash
# Install dependencies
pip install httpx sacrebleu editdistance python-dotenv

# Set your OpenRouter API key in .env
echo "OPENROUTER_API_KEY=sk-or-v1-your-key-here" > .env

# Run
python llm_eval.py
```

For local HuggingFace inference instead of OpenRouter:
```bash
pip install torch transformers bitsandbytes
# Edit llm_eval.py: change PROVIDER = 'huggingface'
python llm_eval.py
```

## Configuration

All config is at the top of `llm_eval.py`:

| Variable | Default | Description |
|----------|---------|-------------|
| `PROVIDER` | `'openrouter'` | `'openrouter'` (cloud API) or `'huggingface'` (local GPU) |
| `N_SAMPLES` | `10` | Max samples per dataset (`None` = use all) |
| `TEMPERATURE` | `0.3` | Sampling temperature |
| `MAX_TOKENS` | `100` | Max tokens in response |
| `HF_DEVICE` | `'auto'` | HuggingFace device: `'auto'`, `'cuda'`, `'cpu'` |
| `HF_QUANTIZE` | `'none'` | HuggingFace quantization: `'none'`, `'4bit'`, `'8bit'` |

## Output

| File | Description |
|------|-------------|
| `results/llm_benchmark_results.csv` | One row per model×dataset with aggregate metrics |
| `results/llm_benchmark_samples.csv` | One row per sample with per-sample scores, REF, and PRED |

## Project Structure

```
llm-eval/
├── .env                              # API key (not committed)
├── llm_eval.py                       # Single benchmark script
├── data/benchmarks/
│   ├── am/qa/amqa_test.json          # Amharic QA dataset
│   └── en/qa/squad_test.json         # English QA dataset
└── results/
    ├── llm_benchmark_results.csv     # Aggregate results
    └── llm_benchmark_samples.csv     # Per-sample results
```

## Dataset JSON Format

```json
{
  "dataset_name": "amqa",
  "task_type": "qa",
  "version": "1.0",
  "license": "Research Use",
  "split": "test",
  "num_samples": 59,
  "samples": [
    {
      "sample_id": "amqa_001",
      "input_text": "የኢትዮጵያ ዋና ከተማ የት ነው?",
      "expected_output": "አዲስ አበባ",
      "context": "ኢትዮጵያ በምስራቅ አፍሪካ የምትገኝ አገር ናት።",
      "metadata": {"topic": "geography", "difficulty": "easy"}
    }
  ]
}
```

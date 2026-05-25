# Amharic Text-to-Speech (TTS) Benchmark Framework

## What Is This?

This is a **reusable benchmarking framework** that evaluates how well different AI models can convert Amharic text into spoken audio. It is not a one-time script — it is designed so that new models and new test datasets can be added with minimal effort, and the entire evaluation runs automatically.

The framework takes in text, generates speech using each model, then measures the quality and accuracy of the generated audio. Results are exported as CSV files for analysis.

## How It Works

The framework follows a simple pipeline:

1. **Load models** — Each TTS model is loaded one at a time onto the GPU
2. **Load test data** — Amharic text samples (with reference audio) are pulled from public datasets
3. **Generate speech** — Each model converts the same set of text samples into audio
4. **Evaluate quality** — The generated audio is scored for naturalness and intelligibility
5. **Export results** — All scores are written to CSV files
6. **Cleanup** — The model is removed from GPU memory, and the next model is loaded

Models are tested sequentially (one at a time) to stay within GPU memory limits. Evaluation tools (MMS-1b-all ASR evaluator and UTMOS MOS scorer) are loaded once and shared across all runs.

## What It Measures

Each generated audio sample is scored on five metrics:

| Metric | Scale | What it tells you |
|--------|-------|-------------------|
| **MOS (Mean Opinion Score)** | 1.0 – 5.0 | How natural and pleasant the audio sounds (higher is better) |
| **WER (Word Error Rate)** | 0.0 – 1.0+ | How many words are wrong when the audio is transcribed back to text (lower is better) |
| **CER (Character Error Rate)** | 0.0 – 1.0+ | Same as WER but at the character level — more fine-grained (lower is better) |
| **Latency** | Seconds | How long it takes to generate one audio clip |
| **RTF (Real-Time Factor)** | Ratio | Generation time divided by audio duration. Below 1.0 means faster than real-time |

**How intelligibility is measured:** The generated audio is fed into **facebook/mms-1b-all** (Meta's multilingual ASR model) which transcribes it back to text. That transcription is compared to the original input text. If the TTS model produced clear, accurate Amharic, the transcription will closely match the original — resulting in low WER/CER. A WER of 1.0 means the audio is essentially unintelligible.

## Evaluation Tools

The framework uses two external AI models as automated evaluators. Both are loaded once at startup and reused across all TTS model evaluations.

### UTMOS (MOS Scorer)

**What it is:** UTokyo-SaruLab MOS prediction model — a neural network trained on thousands of human audio quality ratings.

**What it does:** Takes a raw audio waveform as input and outputs a Mean Opinion Score (1.0–5.0) predicting how natural and pleasant a human listener would rate the audio. This replaces the need for human listening panels, which are slow and expensive.

**Why this tool:** UTMOS produces fast, reproducible scores. Running the same audio through it always gives the same result, unlike human raters who vary between sessions. It was trained on large-scale MOS datasets and correlates well with actual human judgments.

### MMS-1b-all (ASR Evaluator)

**What it is:** `facebook/mms-1b-all` — Meta's Massively Multilingual Speech model with 1 billion parameters, supporting 1,100+ languages including Amharic.

**What it does:** Acts as a neutral "listener" — it transcribes the TTS-generated audio back to text. That transcription is compared to the original input text using WER and CER. If the TTS audio is clear and accurate, the transcription will closely match the original.

**Why this tool:** It supports Amharic natively, so it can fairly evaluate Amharic TTS output without bias toward any specific TTS model. It is used purely as an evaluator here — it is the same model available independently as an ASR system, repurposed to measure TTS intelligibility.

## Supported Model Architectures

The framework currently supports three types of TTS model architectures:

| Architecture | Description | Reference Audio Needed? |
|-------------|-------------|------------------------|
| **VITS** | Lightweight end-to-end TTS. Fast inference, good baseline quality. | No |
| **SpeechT5** | Encoder-decoder TTS with external vocoder and speaker embeddings. | No (uses preset speaker) |
| **XTTS-v2 (Amharic)** | Voice-cloning TTS fine-tuned on 500 hours of Amharic data. Includes Amharic text normalization and transliteration. | Yes (auto-extracted from dataset) |

## Models Evaluated

| Model | Architecture | Status |
|-------|-------------|--------|
| facebook/mms-tts-amh | VITS | Active — best performing |
| AddisuSeteye/speecht5_tts_amharic | SpeechT5 | Active — poor quality |
| AddisuSeteye/speecht5_tts_amharic2 | SpeechT5 | Active — poor quality |
| Lwasinam/amharic-xtts-v2-spitchai-500h | XTTS-v2 Amharic | Gated — requires HuggingFace access approval |

Adding a new model of a supported architecture requires only adding one line to the model registry. Adding a new architecture requires implementing a model loader and a synthesis function — the evaluation, CSV export, and memory management are handled automatically by the framework.

## Test Datasets

Each model is evaluated against three Amharic speech datasets to ensure results are not biased by a single data source:

| Dataset | Source | Description |
|---------|--------|-------------|
| Google FLEURS (am_et) | HuggingFace | Google's multilingual speech benchmark — Amharic Ethiopia subset |
| ALFFA Amharic | GitHub | African language speech corpus — Amharic test set |
| Shunyalabs Amharic | HuggingFace | Community-contributed Amharic speech dataset |

New datasets can be added by specifying the source, field names, and preferred split. The framework supports both cloud-hosted (HuggingFace) and locally cloned datasets.

## Output

The framework produces two CSV files:

### Summary Results (one row per model-dataset combination)
Contains: Dataset, Model, Architecture Type, Average MOS, WER, CER, Average Latency, Average RTF, Number of Samples, Status

If a model fails to load or crashes during evaluation, the row is still written with an error message — no results are silently lost.

### Per-Sample Results (one row per individual text sample)
Contains: Dataset, Model, Architecture Type, Sample Index, Input Text, ASR Transcription, Individual MOS/WER/CER, Latency, RTF, Audio Duration

This enables deeper analysis such as identifying which types of sentences a model struggles with, detecting outliers, and comparing model behavior on identical inputs.

## Deployment

The framework runs as a containerized application (Docker) on a GPU-equipped cloud instance (AWS EC2).

**Infrastructure requirements:**
- GPU with at least 15 GB VRAM (tested on NVIDIA T4)
- ~10 GB disk for the container image and downloaded models
- ~10-15 minutes per model to evaluate 50 samples across 3 datasets

**Deployment steps:**
1. Upload the script and Dockerfile to the cloud instance
2. Build the Docker image
3. Run the container with GPU access and a mounted output directory
4. Retrieve the CSV files from the output directory

For models that require authentication (gated models on HuggingFace), a token can be passed as an environment variable at runtime.

## Benchmark Results (March 2026)

| Model | Avg MOS | Avg WER | Avg CER | Verdict |
|-------|---------|---------|---------|---------|
| **facebook/mms-tts-amh** | **3.23** | **0.49 – 0.74** | **0.16 – 0.22** | **Best available — intelligible Amharic** |
| AddisuSeteye/speecht5_tts_amharic | 2.17 | 1.00 | 0.99 | Produces audio but unintelligible |
| AddisuSeteye/speecht5_tts_amharic2 | 2.28 | 1.00 | 0.99 | Produces audio but unintelligible |
| Lwasinam/amharic-xtts-v2-spitchai-500h | — | — | — | Access restricted — not yet tested |

**Key finding:** Only facebook/mms-tts-amh produces usable Amharic speech. Both SpeechT5 fine-tunes generate audio that sounds speech-like (MOS ~2.2) but contains no recognizable Amharic words (WER = 1.0). The XTTS-v2 Amharic model is the most promising candidate for higher quality but requires access approval from the model author on HuggingFace.

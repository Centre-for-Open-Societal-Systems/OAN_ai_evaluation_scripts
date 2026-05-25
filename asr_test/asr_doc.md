# Amharic Automatic Speech Recognition (ASR) Benchmark Framework

## What Is This?

This is a **reusable benchmarking framework** that evaluates how well different AI models can convert Amharic speech into text. It is not a one-time script — it is designed so that new models and new test datasets can be added with minimal effort, and the entire evaluation runs automatically.

The framework takes in audio recordings with known transcriptions, runs each model on the same audio, and measures how accurately each model transcribes the speech. Results are exported as CSV files for analysis.

## How It Works

The framework follows a simple pipeline:

1. **Load models** — Each ASR model is loaded one at a time onto the GPU
2. **Load test data** — Amharic audio samples (with ground-truth transcriptions) are pulled from public datasets
3. **Transcribe** — Each model converts the same set of audio samples into text
4. **Evaluate accuracy** — The predicted text is compared against the known correct transcription
5. **Export results** — All scores are written to CSV files
6. **Cleanup** — The model is removed from GPU memory, and the next model is loaded

Models are tested sequentially (one at a time) to stay within GPU memory limits. This produces a fair comparison since every model is evaluated on identical audio samples.

## What It Measures

Each transcription is scored on four metrics:

| Metric | Scale | What it tells you |
|--------|-------|-------------------|
| **WER (Word Error Rate)** | 0.0 – 1.0+ | Percentage of words that are wrong in the transcription (lower is better). A WER of 0.22 means roughly 1 in 5 words are incorrect. |
| **CER (Character Error Rate)** | 0.0 – 1.0+ | Same as WER but at the character level — captures partial word errors (lower is better) |
| **Latency** | Seconds | How long it takes to transcribe one audio clip |
| **RTF (Real-Time Factor)** | Ratio | Transcription time divided by audio duration. Below 1.0 means the model transcribes faster than real-time — important for live applications. |

## Supported Model Architectures

The framework currently supports two types of ASR model architectures:

| Architecture | Description | Examples |
|-------------|-------------|----------|
| **Wav2Vec2 family** | Self-supervised speech models fine-tuned for Amharic. Includes Wav2Vec2, XLSR, and W2V-BERT variants. | XLSR-53 Amharic, W2V-BERT 2.0 Amharic, Whisper-tiny Amharic |
| **SeamlessM4T** | Meta's multilingual speech translation model, also capable of speech-to-text. | SeamlessM4T v2 Large |

## Models Evaluated

| Model | Architecture | Description |
|-------|-------------|-------------|
| agkphysics/wav2vec2-large-xlsr-53-amharic | Wav2Vec2 | XLSR-53 pre-trained on 53 languages, fine-tuned on Amharic |
| facebook/seamless-m4t-v2-large | SeamlessM4T | Meta's large multilingual model with Amharic support |
| badrex/w2v-bert-2.0-amharic-asr | Wav2Vec2 | W2V-BERT 2.0 fine-tuned specifically for Amharic ASR |
| b1n1yam/shook-tiny-amharic-stage2-polish | Wav2Vec2 | Whisper-tiny model fine-tuned on 600 hours of Amharic data |

Adding a new model of a supported architecture requires only adding one line to the model registry. Adding a new architecture requires implementing a model loader — the evaluation, CSV export, and memory management are handled automatically by the framework.

## Test Datasets

Each model is evaluated against four Amharic speech datasets to ensure results are robust and not biased by a single data source:

| Dataset | Source | Description |
|---------|--------|-------------|
| Shunyalabs Amharic | HuggingFace | Community-contributed Amharic speech corpus |
| KYAGABA Combined Amharic | HuggingFace | Combined Amharic speech dataset |
| Google FLEURS (am_et) | HuggingFace | Google's multilingual speech benchmark — Amharic Ethiopia subset |
| ALFFA Amharic | GitHub | African language speech corpus — Amharic test set |

New datasets can be added by specifying the source, field names, and preferred split. The framework supports both cloud-hosted (HuggingFace) and locally cloned datasets.

## Output

The framework produces two CSV files:

### Summary Results (one row per model-dataset combination)
Contains: Dataset, Model, Architecture Type, WER, CER, Average Latency, Average RTF, Number of Samples, Status

With 4 models and 4 datasets, this produces 16 rows. If a model fails to load or crashes during evaluation, the row is still written with an error message — no results are silently lost.

### Per-Sample Results (one row per individual audio sample)
Contains: Dataset, Model, Architecture Type, Sample Index, Reference Text, Predicted Text, Individual WER/CER, Latency, RTF

This enables deeper analysis such as identifying which types of utterances a model struggles with, detecting outliers, and comparing model behavior on identical inputs.

## Deployment

The framework runs as a containerized application (Docker) on a GPU-equipped cloud instance (AWS EC2).

**Infrastructure requirements:**
- GPU with at least 15 GB VRAM (tested on NVIDIA T4)
- ~10 GB disk for the container image and downloaded models (some models like SeamlessM4T are ~4 GB)
- 8 GB shared memory recommended for larger models
- ~5-10 minutes per model to evaluate 50 samples across 4 datasets

**Deployment options:**
1. **Automated** — Use the provided shell script that builds and runs the container in one step
2. **Manual** — Build the Docker image and run the container with GPU access and a mounted output directory
3. **Interactive** — Launch the container with an interactive shell for debugging

For models that require authentication (gated models on HuggingFace), a token can be passed as an environment variable at runtime.

## Configuration

The framework is configurable without modifying any logic:

| Setting | Default | Description |
|---------|---------|-------------|
| Number of samples | 50 | How many audio clips to test per dataset per model |
| Output directory | /workspace/ | Where CSV results are written (mounted from host) |
| Dataset list | 4 datasets | Which datasets to evaluate against |
| Model list | 4 models | Which models to benchmark |

## Scalability

The framework is designed to scale in two dimensions:

- **More models** — Adding a model to the registry automatically includes it in the next benchmark run across all datasets
- **More datasets** — Adding a dataset to the registry automatically includes it in the next benchmark run for all models

The total number of evaluations is always Models x Datasets. Adding one model to a 4-dataset benchmark adds 4 new evaluation rows. Adding one dataset to a 4-model benchmark adds 4 new evaluation rows.

## Troubleshooting

| Issue | Likely Cause | Resolution |
|-------|-------------|------------|
| Model fails to load | Insufficient GPU memory or incompatible library version | Try a smaller model or check version compatibility notes in aws_run.md |
| Dataset download fails | Network issue or authentication required | Verify internet connectivity and HuggingFace access |
| All samples fail for a model | Model does not support Amharic well | Check the error column in the CSV — this is a valid finding, not a bug |
| Container runs out of memory | Shared memory too small for model | Increase shared memory allocation when launching the container |

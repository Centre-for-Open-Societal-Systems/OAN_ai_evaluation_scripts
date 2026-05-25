# Azure Speech Benchmark (ASR + TTS)

Benchmarks Azure's paid Speech Services for Amharic against the same datasets used in the open-source benchmarks.

## What it tests

**ASR (Speech-to-Text)**
- Azure Speech `am-ET` locale against 4 datasets (shunyalabs, KYAGABA, FLEURS, ALFFA)
- Metrics: WER, CER, latency, RTF

**TTS (Text-to-Speech)**
- Two neural voices: `am-ET-MekdesNeural` (female), `am-ET-AmehaNeural` (male)
- Same 3 datasets as open-source TTS benchmark (FLEURS, ALFFA, shunyalabs)
- Metrics: MOS (UTMOS), WER/CER (via MMS ASR re-transcription), latency, RTF

## Prerequisites

1. Azure account with Speech Services resource
2. Get your API key and region from Azure Portal > Speech Services > Keys and Endpoint

## How to run

```bash
# Set credentials
export AZURE_SPEECH_KEY='your-key-here'
export AZURE_SPEECH_REGION='eastus'

# Run both benchmarks
chmod +x run_docker.sh
sudo -E bash run_docker.sh
```

Or run individually:

```bash
# Build
docker build -t azure-benchmark .

# ASR only
docker run --rm --gpus all --shm-size=4g \
    -e AZURE_SPEECH_KEY="${AZURE_SPEECH_KEY}" \
    -e AZURE_SPEECH_REGION="${AZURE_SPEECH_REGION}" \
    -v /data/evaluation:/workspace \
    azure-benchmark python3 /app/azure_asr_benchmark.py

# TTS only
docker run --rm --gpus all --shm-size=4g \
    -e AZURE_SPEECH_KEY="${AZURE_SPEECH_KEY}" \
    -e AZURE_SPEECH_REGION="${AZURE_SPEECH_REGION}" \
    -v /data/evaluation:/workspace \
    azure-benchmark python3 /app/azure_tts_benchmark.py
```

## Output

| File | Description |
|------|-------------|
| `azure_asr_benchmark_results.csv` | ASR summary: WER, CER, latency per dataset |
| `azure_asr_benchmark_samples.csv` | ASR per-sample: ref, prediction, individual WER/CER |
| `azure_tts_benchmark_results.csv` | TTS summary: MOS, WER, CER, latency per voice per dataset |
| `azure_tts_benchmark_samples.csv` | TTS per-sample: input text, ASR transcription, MOS |

## Estimated cost

- **ASR**: 50 samples x 4 datasets = ~200 audio clips. At ~10s avg = ~33 min of audio. $1/hr = ~$0.55
- **TTS**: 50 samples x 3 datasets x 2 voices = ~300 synthesis calls. At $15/million chars = ~$0.01
- **Total**: ~$0.56 per full run

## GPU requirement

The TTS benchmark needs a GPU for the UTMOS and MMS-1b-all evaluators (not for Azure API calls). The ASR benchmark can run on CPU since it only calls the Azure API, but uses the same Docker image for simplicity.

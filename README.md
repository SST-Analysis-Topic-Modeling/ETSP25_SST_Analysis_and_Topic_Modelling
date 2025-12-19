# Speech-to-Text Topic Modeling Framework

A research framework for evaluating speech transcription quality and its impact on topic modeling. This project analyzes how STT errors propagate to downstream topic extraction tasks.

**Note**: The project includes an interactive GUI application ([app/app.py](app/app.py)) for hands-on experimentation with speech-to-text and topic modeling. See the [Usage](#usage) section below.

## Research Questions

1. How do different STT models compare with respect to transcription accuracy and processing efficiency?
2. To what extent do transcription errors affect the coherence, stability, and interpretability of topic modeling applied to spoken content?
3. Which combinations of STT and topic modeling methods provide the most effective balance between accuracy, interpretability, and computational cost for different application scenarios?


The framework evaluates across a 3x2 matrix: 3 STT models x 2 speech types (clean vs spontaneous).

## System Architecture

The framework follows a modular architecture with distinct components for transcription, preprocessing, topic modeling, and evaluation:

```
stt-topic-modeling/
├── app/                        # GUI application
│   ├── app.py
│   ├── audio_recorder.py
│   ├── audio_utils.py
│   └── streaming_transcriber.py
├── pipeline/                   # Core pipeline logic
│   ├── pipeline.py
│   └── config.py
├── evaluation/                 # Evaluation framework
│   ├── run_comprehensive_evaluation.py  # Main evaluation script
│   ├── dataset_loader.py
│   └── metrics/
│       ├── cross_encoder_scorer.py
│       ├── generation_metrics.py
│       ├── retrieval_metrics.py
│       ├── topic_coherence.py
│       └── alignment_metrics.py
├── scripts/                    # Utility scripts
│   └── recalculate_stability.py  # Fix stability metrics in evaluation results
├── transcription/              # STT model implementations
│   ├── faster_whisper_transcriber.py
│   ├── whisper_transcriber.py
│   └── transcriber_interface.py
├── preprocessing/              # Text chunking strategies
│   ├── character_text_chunker.py
│   ├── spacy_sentence_chunker.py
│   └── text_chunker_interface.py
├── topic_modeling/             # Topic extraction models
│   ├── bertopic_model.py
│   └── topic_model_interface.py
├── visualize_evaluation.ipynb  # Results visualization notebook
├── data/                       # Evaluation datasets
│   ├── librispeech/           # Clean read speech
│   └── tedtalks/              # Spontaneous presentations
├── docs/                       # Documentation
├── README.md
└── requirements.txt
```

## Installation

Install dependencies:
```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

For GPU acceleration (recommended):
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu124
```

**Additional Requirements:**
- **FFmpeg**: Required for audio processing. See [docs/INSTALL_FFMPEG.md](docs/INSTALL_FFMPEG.md) for installation instructions.
- **Google Cloud**: For full evaluation using Google Cloud Speech-to-Text API, you need:
  - Google Cloud Storage API enabled
  - Google Cloud Speech-to-Text API enabled
  - Service account credentials (JSON file)

## Usage

### GUI Application

Run the interactive interface:
```bash
python app/app.py
```

Features: audio recording, model selection, real-time transcription, topic visualization.

### Command-Line Pipeline

Process audio files:
```bash
python pipeline/pipeline.py path/to/audio.wav
```

Batch processing:
```bash
python pipeline/pipeline.py audio1.wav audio2.wav audio3.wav
```

## Evaluation

### Full Comprehensive Evaluation

Run complete analysis across all STT models and topic models (as used in final evaluation):

```bash
# Set Google Cloud credentials for Google Cloud Speech-to-Text API
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\path\to\your\credentials.json"

# Run full evaluation: 3 STT models × 2 topic models × 2 datasets
python evaluation/run_comprehensive_evaluation.py \
    --stt-models google small.en base.en \
    --topic-models bertopic lda \
    --librispeech 50 \
    --tedtalks 20 \
    --stability-runs 3
```

**Parameters:**
- `--stt-models`: STT models to evaluate (google, small.en, base.en)
- `--topic-models`: Topic models to use (bertopic, lda)
- `--librispeech`: Number of LibriSpeech samples (50 for full evaluation)
- `--tedtalks`: Number of TED Talks samples (20 for full evaluation)
- `--stability-runs`: Runs per model to measure stability (3 recommended)

This evaluates:
- **Transcription quality**: WER, CER, error breakdown (insertions/deletions/substitutions)
- **Topic quality**: Coherence (C_v, U_mass, C_npmi), stability (Jaccard similarity)
- **Error propagation**: Correlation between STT errors and topic coherence degradation

Results saved to `evaluation_results/comprehensive_evaluation_[timestamp].json`.

### Recalculating Stability Metrics

If you need to recalculate stability metrics from existing evaluation results:

```bash
python scripts/recalculate_stability.py evaluation_results/comprehensive_evaluation_[timestamp].json
```

This creates a new file `comprehensive_evaluation_[timestamp]_fixed.json` with corrected stability metrics (Jaccard similarity, cosine distance). Useful if the original evaluation had calculation issues.

### Visualization

After evaluation completes, visualize results in Jupyter:

```bash
jupyter notebook visualize_evaluation.ipynb
```

The notebook automatically loads all evaluation results from the same time window and generates:
- Transcription accuracy comparison (WER/CER by dataset and model)
- Error type breakdown (insertions, deletions, substitutions)
- Topic coherence metrics (C_v, U_mass, C_npmi)
- Stability analysis (Jaccard similarity across runs)
- Error propagation analysis

All visualizations are saved to `evaluation_results/visualizations/`.

### Datasets

Two evaluation datasets:
- **LibriSpeech**: Clean read speech (download from openslr.org/12, extract to `data/librispeech/`)
- **TED Talks**: Spontaneous presentations (audio files in `data/tedtalks/`)

### Quick Testing

For faster testing with fewer samples:
```bash
python evaluation/run_comprehensive_evaluation.py \
    --stt-models small.en \
    --topic-models bertopic \
    --librispeech 10 \
    --tedtalks 10 \
    --stability-runs 1
```

## Configuration

Key parameters in `pipeline/config.py`:
- `model_size`: Whisper model (tiny.en, base.en, small.en, medium.en)
- `device`: cuda/cpu (auto-detects by default)
- `model_type`: bertopic or lda
- `chunk_size`: Characters per chunk (default: 100)
- `min_topic_size`: Minimum documents per topic (default: 2)

## Metrics

### Transcription Accuracy
- WER: Word-level errors
- CER: Character-level errors
- Error breakdown: Insertion/deletion/substitution rates

### Topic Quality
- Coherence: C_v, U_mass, C_npmi
- Stability: Jaccard similarity across runs
- Diversity: Unique words across topics

### Error Propagation
- Dominant error type identification
- Error-coherence correlation
- Sensitivity: Coherence degradation per WER unit

## Results

The comprehensive evaluation across 3 STT models × 2 topic models × 2 datasets reveals key insights into transcription quality and its impact on topic modeling:

### Transcription Accuracy
![Transcription Accuracy](evaluation_results/visualizations/transcription_accuracy.png)

Comparison of Word Error Rate (WER) and Character Error Rate (CER) across models and datasets. Note the significant performance degradation on spontaneous speech (TED Talks) compared to clean read speech (LibriSpeech).

### Error Type Breakdown
![Error Breakdown](evaluation_results/visualizations/error_breakdown.png)

Distribution of insertion, deletion, and substitution errors by model and dataset. Insertions dominate in spontaneous speech (TED Talks), while error rates are more balanced in clean speech (LibriSpeech).

### Topic Coherence
![Topic Coherence](evaluation_results/visualizations/topic_coherence.png)

Multi-metric coherence evaluation (C_v, U_mass, C_npmi) showing how transcription quality affects downstream topic modeling performance.

### Topic Stability
![Topic Stability](evaluation_results/visualizations/topic_stability.png)

Jaccard similarity across 3 independent runs demonstrates topic model consistency under different transcription conditions.

### Error Propagation Analysis
![Error Propagation](evaluation_results/visualizations/error_propagation.png)

Correlation between STT error rates and topic coherence degradation, revealing which error types most significantly impact topic quality.

### Cross-Dataset Comparison
![Cross-Dataset Comparison](evaluation_results/visualizations/cross_dataset_comparison.png)

Direct comparison of model performance between clean (LibriSpeech) and spontaneous (TED Talks) speech datasets.

## Documentation

See [docs/COMPREHENSIVE_EVALUATION.md](docs/COMPREHENSIVE_EVALUATION.md) for full research methodology.

## License

This project is for academic research. Refer to individual library licenses for commercial use.

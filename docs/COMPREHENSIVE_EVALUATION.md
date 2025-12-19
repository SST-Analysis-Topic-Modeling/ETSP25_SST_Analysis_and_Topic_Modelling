# Comprehensive Evaluation Guide

## Evaluation Framework

The evaluation system implements a rigorous **3 × 2 × 2 matrix design**:

- **3 STT Models**: Google Cloud Speech-to-Text, Whisper small.en, Whisper base.en
- **2 Topic Models**: BERTopic and LDA
- **2 Speech Types**: Clean/controlled (LibriSpeech) + Natural/spontaneous (TED Talks)

## Key Metrics Evaluated

### 1. Transcription Quality Metrics

#### Standard Metrics
- **WER (Word Error Rate)**: Percentage of word-level errors
- **CER (Character Error Rate)**: Percentage of character-level errors

#### Detailed Error Analysis (TA Requirement)
The system breaks down errors into three categories:

- **Insertions**: Words added by STT that aren't in reference
  - `insertion_rate = insertions / reference_length`
- **Deletions**: Words in reference but missing from STT output
  - `deletion_rate = deletions / reference_length`
- **Substitutions**: Words incorrectly transcribed as different words
  - `substitution_rate = substitutions / reference_length`

**Research Question**: Does deletion rate harm topic coherence more than substitutions?

### 2. Topic Modeling Quality Metrics

#### Coherence Metrics
- **C_v Coherence**: Measures semantic similarity of top words
- **U_mass Coherence**: Measures co-occurrence patterns
- **C_npmi Coherence**: Normalized pointwise mutual information

#### Topic Stability Metrics (TA Requirement)

The system evaluates topic stability by running models multiple times on perturbed data:

- **Jaccard Similarity**: Compares top-N words across runs
  - `jaccard = |topic1 ∩ topic2| / |topic1 ∪ topic2|`
  - Range: [0, 1], higher is more stable

- **Cosine Distance**: Compares topic-word distributions
  - `cosine_sim = (dist1 · dist2) / (||dist1|| × ||dist2||)`
  - Captures distributional similarity

**Implementation**: Run topic modeling 3+ times with same transcripts, compare resulting topics using Jaccard similarity of top-10 words.

### 3. Error Propagation Analysis (TA Requirement)

The system analyzes how different error types affect downstream topic modeling:

#### Error Impact Categories
- **Total Error Rate**: Sum of insertion + deletion + substitution rates
- **Dominant Error Type**: Which error type is most frequent
- **Error-Coherence Ratio**: `total_error_rate / coherence_c_v`
- **Error Sensitivity**: How much coherence degrades per unit WER increase

#### Analysis Questions
1. Do deletions harm coherence more than substitutions?
2. Which error types cause the most topic instability?
3. How does error propagation differ between clean vs spontaneous speech?

## Usage

### Full Comprehensive Evaluation

Run all metrics across all model combinations:

```powershell
$env:GOOGLE_APPLICATION_CREDENTIALS = "C:\path\to\your\credentials.json"

python evaluation/run_comprehensive_evaluation.py `
    --stt-models google small.en base.en `
    --topic-models bertopic lda `
    --librispeech 50 `
    --tedtalks 20 `
    --stability-runs 3
```

**Parameters**:
- `--stt-models`: STT models to evaluate (google, small.en, base.en)
- `--topic-models`: Topic models to use (bertopic, lda)
- `--librispeech`: Number of LibriSpeech samples (50 for full evaluation)
- `--tedtalks`: Number of TED Talks samples (20 for full evaluation)
- `--stability-runs`: Number of runs for stability analysis (3 recommended)

### Quick Testing

For faster testing with fewer samples:

```powershell
python evaluation/run_comprehensive_evaluation.py `
    --stt-models small.en `
    --topic-models bertopic `
    --librispeech 10 `
    --tedtalks 10 `
    --stability-runs 1
```

### Output Structure

Results are saved to `evaluation_results/comprehensive_evaluation_TIMESTAMP.json` with the following structure:

```json
{
  "metadata": {
    "stt_model": "small.en",
    "topic_model": "bertopic",
    "timestamp": "20251218_130555",
    "num_stability_runs": 3
  },
  "transcription": {
    "librispeech": {"wer": 0.23, "cer": 0.12, "insertions": 15, "deletions": 18, "substitutions": 22},
    "tedtalks": {"wer": 0.94, "cer": 1.02, "insertions": 145, "deletions": 203, "substitutions": 189}
  },
  "topic_modeling": {
    "librispeech": {"coherence_c_v": 0.68, "coherence_u_mass": -2.3, "coherence_c_npmi": 0.12},
    "tedtalks": {"coherence_c_v": 0.45, "coherence_u_mass": -4.1, "coherence_c_npmi": 0.08}
  },
  "stability": {
    "librispeech": {"avg_jaccard_similarity": 0.43, "jaccard_std": 0.08},
    "tedtalks": {"avg_jaccard_similarity": 0.23, "jaccard_std": 0.12}
  },
  "error_propagation": {
    "librispeech": {"dominant_error_type": "substitution", "error_coherence_ratio": 0.82},
    "tedtalks": {"dominant_error_type": "deletion", "error_coherence_ratio": 4.78}
  }
}
```

### Recalculating Stability Metrics

If stability metrics need to be recalculated from existing evaluation results:

```powershell
python scripts/recalculate_stability.py evaluation_results/comprehensive_evaluation_TIMESTAMP.json
```

This creates `comprehensive_evaluation_TIMESTAMP_fixed.json` with corrected stability metrics. 



### Error Type Breakdown

Transcription errors are decomposed into:
1. **Insertions**: Extra words added
2. **Deletions**: Words omitted
3. **Substitutions**: Incorrect word replacements

All three rates are calculated and stored separately.

### Error Propagation Analysis

The system explicitly analyzes:
1. Which error type dominates in each dataset
2. How each error type affects topic coherence
3. Differential impact: "Does deletion harm coherence more than substitution?"
4. Error sensitivity: coherence degradation per unit WER increase



## Example Analysis Workflow

1. **Run comprehensive evaluation**:
   ```powershell
   $env:GOOGLE_APPLICATION_CREDENTIALS = "C:\path\to\your\credentials.json"
   python evaluation/run_comprehensive_evaluation.py `
       --stt-models google small.en base.en `
       --topic-models bertopic lda `
       --librispeech 50 `
       --tedtalks 20 `
       --stability-runs 3
   ```

2. **Visualize results**:
   ```powershell
   jupyter notebook visualize_evaluation.ipynb
   ```
   
   The notebook automatically:
   - Loads all 6 model combinations from the same evaluation batch
   - Generates comparison graphs for WER/CER, error breakdowns, coherence, and stability
   - Saves visualizations to `evaluation_results/visualizations/`

3. **Examine results**:
   - Check WER breakdown (insertions vs deletions vs substitutions)
   - Identify dominant error type per dataset
   - Compare topic coherence between datasets
   - Analyze error-coherence correlation
   - Compare model performance across clean vs spontaneous speech

4. **Report findings** (example from actual evaluation):
   - "TED Talks show 70% higher WER than LibriSpeech (94% vs 24%)"
   - "Deletion rate dominates in spontaneous speech"
   - "Google Cloud STT achieves lowest WER on clean speech"
   - "Topic stability (Jaccard) ranges from 0.17 to 0.43 across models"
   - "BERTopic shows higher coherence than LDA on both datasets"

## Common Error Types by STT Models

The evaluation identifies patterns like:
- **Google Cloud Speech-to-Text**: Best on clean speech, struggles with spontaneous speech
- **Whisper small.en**: Balanced error profile, good for both datasets
- **Whisper base.en**: Similar to small.en with slightly better accuracy

## Integration with Project Components

The comprehensive evaluation script integrates with:
- `evaluation/dataset_loader.py`: Load LibriSpeech/TED Talks datasets
- `evaluation/metrics/alignment_metrics.py`: Detailed WER/CER error analysis
- `evaluation/metrics/topic_coherence.py`: Coherence calculations (C_v, U_mass, C_npmi)
- `pipeline/pipeline.py`: STT + topic modeling pipeline
- `pipeline/config.py`: Model configurations
- `scripts/recalculate_stability.py`: Fix stability metrics if needed
- `visualize_evaluation.ipynb`: Generate publication-quality visualizations

## Visualization

The project includes a comprehensive visualization notebook:

```powershell
jupyter notebook visualize_evaluation.ipynb
```

**Generated Visualizations**:
1. **WER/CER Comparison**: Bar charts comparing transcription accuracy across models and datasets
2. **Error Type Breakdown**: Stacked bar charts showing insertion/deletion/substitution rates
3. **Topic Coherence**: Multi-metric comparison (C_v, U_mass, C_npmi) across models
4. **Stability Analysis**: Jaccard similarity distributions across multiple runs
5. **Error Propagation**: Scatter plots correlating STT errors with topic quality

All graphs are saved to `evaluation_results/visualizations/` in PNG format.

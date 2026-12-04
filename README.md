# SpeakEasy AI

An English-to-Turkish voice translator that shows every step. You speak English; the app shows the English transcript and the Turkish translation and plays the Turkish speech, so you can see which stage caused an error.

NLP Capstone, Track A (Project 2), Quinnipiac University. Team: Tuana Turhan, Maximus Riat, Thomas Morrissey.

## Pipeline

```
English audio → Whisper (speech recognition) → MarianMT (translation) → gTTS (Turkish speech)
```

Our own addition is a **confidence-based model selection** for speech recognition. Every clip is first transcribed with Whisper-small. If the model's confidence (token-weighted mean log-probability) is below -0.355, the clip is re-run with Whisper large-v3-turbo. About 20% of clips are re-run.

We compared MarianMT (opus-mt-tc-big-en-tr) with NLLB-200 and kept MarianMT.

## Repository structure

```
notebooks/    one notebook per step (run in the order below) and the Gradio app
src/          pipeline.py: transcribe, translate, synthesize, detect_language, transcribe_cascade
data/         data/README.md explains how the FLEURS subset and noisy audio are created
outputs/      result files (ASR, MT, TTS, latency, human evaluation)
evaluation/   evaluation set: 300 test cases, key examples, human evaluation sentence ids
```

Audio files (FLEURS clips, noisy versions, gTTS output) are not stored in the repository. The notebooks create them.

## Setup

The project runs on Google Colab with a T4 GPU (Runtime → Change runtime type → T4 GPU).

1. Copy this repository into a Google Drive folder named `SpeakEasy` (path: `/content/drive/MyDrive/SpeakEasy`).
2. In each notebook, mount Google Drive and install the requirements:

```python
from google.colab import drive
drive.mount('/content/drive')
!pip install -q -r /content/drive/MyDrive/SpeakEasy/requirements.txt
```

## How to reproduce the results

Run the notebooks in this order:

| Step | Notebook | What it does | Output |
|---|---|---|---|
| 0 | `00_setup.ipynb` | Creates the folder structure | folders |
| 1 | `01_data_prep.ipynb` | 100 FLEURS test sentences (seed 42), speed groups | `data/fleurs_subset.csv`, clean audio |
| 2 | `02_noise.ipynb` | Café noise (DEMAND SCAFE) at 20 dB and 10 dB SNR | noisy audio |
| 3 | `03_model_evaluation.ipynb` | ASR (Whisper base, small, turbo) and MT (MarianMT, NLLB-200) | `outputs/asr_results.csv`, `outputs/mt_results.csv` |
| 4 | `04_cascade_latency.ipynb` | Confidence threshold for model selection, GPU and CPU latency | threshold in `src/pipeline.py`, `outputs/latency.csv`, `outputs/latency_cpu.csv` |
| 5 | `05_tts.ipynb` | Turkish speech with gTTS, intelligibility check, human evaluation sheet | `outputs/tts_manifest.csv`, `outputs/tts_eval.csv`, `outputs/human_eval*.csv` |
| 6 | `06_error_analysis.ipynb` | Which stage caused each error (ASR, MT, TTS) | tables in the report |
| 7 | `07_evaluation_dataset.ipynb` | Builds the evaluation set | `evaluation/*.csv` |
| | `app.ipynb` | Gradio app (live demo) | web app |

## Main results

Mean per-sentence word error rate (%), 100 FLEURS sentences:

| Model | Clean | 20 dB | 10 dB |
|---|---|---|---|
| Whisper-base | 10.42 | 11.43 | 15.22 |
| Whisper-small | 6.90 | 7.05 | 8.88 |
| Whisper large-v3-turbo | 5.53 | 5.38 | 6.12 |
| Model selection (ours) | 6.13 | 5.80 | 6.86 |

Model selection closes about two thirds of the gap between Whisper-small and turbo.

Mean ASR time per clip (seconds):

| | Whisper-small | Turbo | Model selection |
|---|---|---|---|
| GPU (T4) | 0.69 | 0.58 | 0.81 |
| CPU (20 clips) | 7.2 | 26.9 | 12.7 |

On a CPU, model selection takes 47% of turbo's time. On a GPU, turbo alone is faster, so model selection is useful mainly when no GPU is available.

Translation on correct transcripts (corpus BLEU / chrF):

| Model | BLEU | chrF |
|---|---|---|
| MarianMT | 30.93 | 63.28 |
| NLLB-200 600M | 23.03 | 56.85 |
| NLLB-200 1.3B | 25.03 | 59.01 |

Human evaluation (30 sentences, blind A/B, 1 to 5): MarianMT meaning 4.20 and fluency 4.70; NLLB-200 meaning 3.63 and fluency 4.53.

TTS intelligibility (gTTS output transcribed back with Whisper-small): mean WER 8.79%.

See the report for the full results and the error analysis.

## Limitations

The confidence threshold was tuned on the same 100 sentences it was tested on. FLEURS sentences are read speech, so results on spontaneous speech may be lower.

## References

- A. Conneau et al., "FLEURS: Few-shot learning evaluation of universal representations of speech," IEEE SLT, 2022.
- A. Radford et al., "Robust speech recognition via large-scale weak supervision," ICML, 2023.
- J. Tiedemann and S. Thottingal, "OPUS-MT: Building open translation services for the world," EAMT, 2020.
- NLLB Team, "No language left behind: Scaling human-centered machine translation," arXiv:2207.04672, 2022.
- J. Thiemann, N. Ito and E. Vincent, "The Diverse Environments Multi-channel Acoustic Noise Database (DEMAND)," ICA, 2013.
- gTTS (Google Text-to-Speech Python library), https://github.com/pndurette/gTTS

# SpeakEasy AI

An English-to-Turkish voice translator that shows every step. You speak English; the app shows the English transcript, the Turkish translation and plays the Turkish speech, so you can see which stage caused an error.

NLP Capstone, Track A (Project 2). Team: Tuana Turhan, Maximus Riat, Thomas Morrissey.

## Pipeline

```
English audio → Whisper (speech recognition) → MarianMT / NLLB-200 (translation) → gTTS (Turkish speech)
```

Our own addition is a **confidence-based model selection**: every clip is first transcribed with Whisper-small, and only clips with a low confidence score are re-run with Whisper large-v3-turbo.

## Repository structure

```
notebooks/   one notebook per task (run in the order below)
src/         pipeline.py: transcribe, translate, synthesize, detect_language, transcribe_cascade
data/        fleurs_subset.csv (audio is generated, see data/README.md)
outputs/     result files: asr_results.csv, mt_results.csv, tts_eval.csv, human_eval.csv, ...
report/      final report (PDF)
slides/      presentation slides
```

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
| 1 | `Setup.ipynb` | Creates the folder structure | folders |
| 2 | `Data_prep.ipynb` | FLEURS subset, speed groups | `data/fleurs_subset.csv`, `data/audio_clean/` |
| 3 | `noise.ipynb` | Café noise at 20 dB and 10 dB SNR | `data/audio_noisy_*` |
| 4 | `Model_evaluation.ipynb` | ASR (base, small, turbo) and MT (MarianMT, NLLB) | `outputs/asr_results.csv`, `outputs/mt_results.csv` |
| 5 | `05_tts.ipynb` | Turkish speech with gTTS, human evaluation scoring | `outputs/tts_audio/`, `outputs/tts_manifest.csv`, `outputs/human_eval.csv` |
| 6 | `cascade.ipynb` | Threshold for the model selection | threshold in `src/pipeline.py` |
| 7 | `app.ipynb` | Gradio app (live demo) | web app |

TODO before Dec 3: confirm notebook names and order with the team.

## Main results

Mean per-sentence word error rate (%), 100 FLEURS sentences:

| Model | Clean | 20 dB | 10 dB |
|---|---|---|---|
| Whisper-base | 10.42 | 11.43 | 15.22 |
| Whisper-small | 6.90 | 7.05 | 8.88 |
| Whisper large-v3-turbo | 5.53 | 5.38 | 6.12 |
| Model selection (ours) | 6.13 | 5.80 | 6.86 |

Translation on correct transcripts: MarianMT 30.93 BLEU / 63.28 chrF, NLLB-200 600M 23.03 / 56.85.
Human evaluation (30 sentences, meaning 1–5): MarianMT 4.20, NLLB-200 3.63.

See the report for the full results.

## References

- A. Conneau et al., "FLEURS: Few-shot learning evaluation of universal representations of speech," IEEE SLT, 2022.
- A. Radford et al., "Robust speech recognition via large-scale weak supervision," ICML, 2023.
- J. Tiedemann and S. Thottingal, "OPUS-MT: Building open translation services for the world," EAMT, 2020.
- NLLB Team, "No language left behind: Scaling human-centered machine translation," arXiv:2207.04672, 2022.

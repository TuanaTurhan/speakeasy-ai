# Data

Audio files are not stored in this repository. They are created by the notebooks:

1. `notebooks/Data_prep.ipynb` downloads the FLEURS test split (English `en_us`, Turkish `tr_tr`) from Hugging Face (`google/fleurs`), pairs the sentences by id, selects 100 sentences (seed 42) and saves:
   - `data/fleurs_subset.csv` (id, audio_path, en_text, tr_text, duration_s, words_per_sec, speed_group)
   - `data/audio_clean/` (100 WAV files, 16 kHz)
2. `notebooks/noise.ipynb` mixes café background noise into the clean clips at 20 dB and 10 dB SNR:
   - `data/audio_noisy_20db/`, `data/audio_noisy_10db/`

FLEURS is released under the CC BY 4.0 license (Conneau et al., 2022).

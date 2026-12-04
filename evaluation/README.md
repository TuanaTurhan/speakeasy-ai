# SpeakEasy AI: evaluation dataset

Test set used for all experiments in our report.

## Contents
- test_cases.csv: 300 test cases = 100 FLEURS sentences x 3 conditions (clean, 20 dB, 10 dB SNR cafe noise).
  Columns: case_id, sentence_id, condition, speed_group (slow/normal/fast by words per second), words_per_sec,
  audio_path, en_reference (English transcript), tr_reference (Turkish reference translation).
- key_examples.csv: 6 sentences we discuss in the report and demo, with what we observed.
- human_eval_ids.csv: the 30 sentences scored in the human evaluation (10 per speed group).
- audio.zip: the 300 audio files (16 kHz WAV), same paths as in test_cases.csv.

## Source and license
Sentences and audio come from the FLEURS test split (English en_us, Turkish tr_tr), released under CC BY 4.0.
A. Conneau et al., "FLEURS: Few-shot learning evaluation of universal representations of speech," IEEE SLT, 2022.
Selection: 100 sentences paired by FLEURS sentence id, random seed 42 (notebooks/Data_prep.ipynb).
Noise: cafe background noise mixed at 20 dB and 10 dB SNR (notebooks/noise.ipynb).

## How to use
For each row, run the audio through the system and compare:
- the English transcript with en_reference (WER),
- the Turkish translation with tr_reference (BLEU, chrF).

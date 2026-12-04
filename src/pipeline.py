import time
import hashlib
from gtts import gTTS

_cache = {}

CASCADE_THRESHOLD = -0.355   # tuned in cascade.ipynb: ~20% escalation

def _device():
    import torch
    return 'cuda' if torch.cuda.is_available() else 'cpu'


def _whisper(model_name):
    import whisper
    key = f'whisper_{model_name}'
    if key not in _cache:
        _cache[key] = whisper.load_model(model_name, device=_device())
    return _cache[key]


def transcribe(audio_path, model_name='small'):
    """English audio file -> English text. model_name: 'base' or 'small'."""
    model = _whisper(model_name)
    result = model.transcribe(audio_path, language='en', fp16=(_device() == 'cuda'))
    return result['text'].strip()


MT_MODELS = {
    'marian': 'Helsinki-NLP/opus-mt-tc-big-en-tr',
    'nllb': 'facebook/nllb-200-distilled-600M',
}


def _mt(model_name):
    from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
    key = f'mt_{model_name}'
    if key not in _cache:
        name = MT_MODELS[model_name]
        if model_name == 'nllb':
            tok = AutoTokenizer.from_pretrained(name, src_lang='eng_Latn')
        else:
            tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForSeq2SeqLM.from_pretrained(name).to(_device())
        model.eval()
        _cache[key] = (tok, model)
    return _cache[key]


def translate(text, model_name='marian'):
    """English text -> Turkish text. model_name: 'marian' or 'nllb'."""
    import torch
    tok, model = _mt(model_name)
    inputs = tok(text, return_tensors='pt', truncation=True).to(model.device)
    kwargs = {'max_new_tokens': 256}
    if model_name == 'nllb':
        kwargs['forced_bos_token_id'] = tok.convert_tokens_to_ids('tur_Latn')
    with torch.no_grad():
        out = model.generate(**inputs, **kwargs)
    return tok.decode(out[0], skip_special_tokens=True)


def synthesize(text, out_path=None, lang='tr', retries=3):
    """Turn Turkish text into speech. Returns the path of the .mp3 file."""
    text = (text or '').strip()
    if not text:
        raise ValueError('synthesize() got empty text')

    if out_path is None:
        name = hashlib.md5(text.encode('utf-8')).hexdigest()[:12]
        out_path = f'/tmp/tts_{name}.mp3'

    for attempt in range(retries):
        try:
            gTTS(text=text, lang=lang).save(out_path)
            return out_path
        except Exception as e:
            if attempt == retries - 1:
                raise
            print(f'gTTS failed ({e}), retrying...')
            time.sleep(2 * (attempt + 1))


def detect_language(audio_path, model_name='small'):
    """Returns a language code like 'en' using Whisper's built-in detection."""
    import whisper
    model = _whisper(model_name)
    audio = whisper.pad_or_trim(whisper.load_audio(audio_path))
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(model.device)
    _, probs = model.detect_language(mel)
    return max(probs, key=probs.get)


def transcribe_with_confidence(audio_path, model_name='small'):
    """English audio -> (text, confidence). Confidence = token-weighted mean of
    Whisper's per-segment avg_logprob (<= 0; closer to 0 = more confident)."""
    model = _whisper(model_name)
    result = model.transcribe(audio_path, language='en', fp16=(_device() == 'cuda'))
    segments = result['segments']
    n_tokens = sum(len(s['tokens']) for s in segments)
    if n_tokens == 0:
        return result['text'].strip(), float('-inf')
    conf = sum(s['avg_logprob'] * len(s['tokens']) for s in segments) / n_tokens
    return result['text'].strip(), conf


def transcribe_cascade(audio_path, threshold=CASCADE_THRESHOLD, first='small', second='turbo'):
    """Run the cheap model; if its confidence is below threshold, re-run with the big one.
    Returns (text, model_used, first_model_confidence)."""
    text, conf = transcribe_with_confidence(audio_path, first)
    if conf >= threshold:
        return text, first, conf
    text, _ = transcribe_with_confidence(audio_path, second)
    return text, second, conf
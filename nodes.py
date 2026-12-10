"""One-node wrapper around VelvetVoice (github.com/ysharma3501/VelvetVoice, Apache-2.0; weights CC-BY-4.0).

Everything loads from {ComfyUI}/models/velvet, staged ahead of the run; nothing is fetched at run time.
"""
import os
import re
import tempfile

import torch

try:
    import folder_paths
    MODELS = os.path.join(folder_paths.models_dir, "velvet")
except ImportError:
    MODELS = os.environ.get("VELVET_MODELS", "models/velvet")

EMOTIONS = ("calm", "happy", "sad", "angry", "fearful", "surprise", "disgust")
_CACHE = {}


def _path(*parts):
    path = os.path.join(MODELS, *parts)
    if not os.path.exists(path):
        raise FileNotFoundError(f"VelvetVoice file not staged: {path}")
    return path


def _cached(key, build):
    if key not in _CACHE:
        _CACHE[key] = build()
    return _CACHE[key]


def _engine(bundle, flow_gain, device):
    from velvet_tts import VelvetTTS, _cuda
    from velvet_tts._runtime import Runtime

    # CUDA graph capture aborts the process under ComfyUI's cudaMallocAsync allocator
    # ("CUDA error: invalid argument" on free), so use the plain runtime on GPU too.
    _cuda.CUDARuntime = lambda model, voice, size, capacity: Runtime(model, voice, size, capacity, 16)

    return _cached(("tts", bundle, flow_gain, device), lambda: VelvetTTS(
        bundle=_path("tts_backbone", f"velvet_{bundle}.pt"), device=device, codec="48k", flow_gain=flow_gain))


def _designed_voice(description, emotion, emotion_strength, gender, device):
    """Text description -> short 24 kHz reference clip (audio, rate) that the TTS then clones."""
    from velvet_tts.controls import search

    def codec(_device):
        from miocodec import MioCodecModel

        def load():
            hub = torch.hub.get_dir()
            torch.hub.set_dir(_path("torch_hub"))  # holds checkpoints/wavlm_base_plus.pth
            try:
                model = MioCodecModel.from_pretrained(
                    config_path=_path("miocodec", "config.yaml"),
                    weights_path=_path("miocodec", "model.safetensors"))
            finally:
                torch.hub.set_dir(hub)
            return model.eval().to(_device)

        return _cached(("mio", _device), load)

    def encoder(_device):
        from sentence_transformers import SentenceTransformer

        return _cached(("granite", _device), lambda: SentenceTransformer(_path("granite"), device=_device))

    search._codec, search._encoder = codec, encoder
    library = search.VoiceLibrary(device=device, index_path=_path("voice_generator", "references.pt"),
                                  models_path=_path("voice_generator", "transforms.pt"))
    controls = {}
    if emotion:
        controls.update(emotion=emotion, emotion_strength=emotion_strength)
    if gender:
        controls.update(gender=gender, gender_strength=1.0)
    result = library.generate(description, **controls)
    print(f"[VelvetVoice] designed voice from reference '{result.match.voice_id}' (score {result.match.score:.2f})")
    return result.audio, result.sample_rate


def _write_reference(audio, rate, seconds=20):
    from scipy.io import wavfile

    audio = audio.float().cpu()
    if audio.ndim > 1:
        audio = audio.reshape(-1, audio.shape[-1]).mean(0)
    audio = audio[: int(seconds * rate)]
    if audio.numel() < rate:
        raise ValueError("The voice clip is too short; use at least 3 seconds of clean speech.")
    handle, path = tempfile.mkstemp(suffix=".wav")
    os.close(handle)
    wavfile.write(path, int(rate), audio.numpy())
    return path


def _normalize(text):
    """Spell out numbers and symbols, a few sentences at a time (the model has a 512-token context)."""
    from velvet_tts.text_normalizer.model_cpp import SpeechTextNormalizer

    model = _cached(("normalizer",), lambda: SpeechTextNormalizer(
        _path("text_normalizer", "text_normalizer.gguf"), n_gpu_layers=0))
    chunks = [""]
    for sentence in re.split(r"(?<=[.!?])\s+", text):
        if chunks[-1] and len(chunks[-1]) + len(sentence) > 240:
            chunks.append("")
        chunks[-1] = f"{chunks[-1]} {sentence}".strip()
    return " ".join(model.normalize(chunk, max_tokens=240) if re.search(r"[^A-Za-z\s.,!?;:'\"()-]", chunk)
                    else chunk for chunk in chunks)


class VelvetVoiceSpeak:
    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "text": ("STRING", {"multiline": True, "default": "Hello, this is VelvetVoice."}),
                "voice": ("STRING", {"default": "anna"}),
                "emotion": ("STRING", {"default": ""}),
                "gender": ("STRING", {"default": ""}),
                "speed": ("FLOAT", {"default": 1.0, "min": 0.5, "max": 1.5, "step": 0.05}),
                "pitch": ("FLOAT", {"default": 0.0, "min": -5.0, "max": 5.0, "step": 0.5}),
                "emotion_strength": ("FLOAT", {"default": 0.7, "min": 0.0, "max": 2.0, "step": 0.05}),
                "normalize": ("INT", {"default": 1, "min": 0, "max": 1}),
                "bundle": (["small", "mini"],),
                "flow_gain": ("FLOAT", {"default": 1.0, "min": 0.8, "max": 1.2, "step": 0.05}),
                "seed": ("INT", {"default": 101, "min": 0, "max": 2**63 - 1}),
            },
            "optional": {"reference_audio": ("AUDIO",)},
        }

    RETURN_TYPES = ("AUDIO",)
    FUNCTION = "speak"
    CATEGORY = "audio/velvetvoice"

    def speak(self, text, voice, emotion, gender, speed, pitch, emotion_strength, normalize, bundle, flow_gain,
              seed, reference_audio=None):
        text = text.strip()
        if not text:
            raise ValueError("No text to speak.")
        device = "cuda" if torch.cuda.is_available() else "cpu"
        emotion, gender = emotion.strip().lower(), gender.strip().lower()
        if emotion and emotion not in EMOTIONS:
            raise ValueError(f"Unknown emotion '{emotion}'. Use one of: {', '.join(EMOTIONS)}.")
        if gender and gender not in ("male", "female"):
            raise ValueError(f"Unknown gender '{gender}'. Use male or female.")

        with torch.inference_mode(False), torch.no_grad():
            if normalize:
                text = _normalize(text)
                print(f"[VelvetVoice] speaking: {text}")
            tts = _engine(bundle, round(flow_gain, 3), device)
            presets = tts._bundle_data["voices"]
            name = voice.strip().lower().replace(" ", "_")
            reference = None
            if reference_audio is not None:
                reference = _write_reference(reference_audio["waveform"][0], reference_audio["sample_rate"])
            elif name not in presets:
                if not name:
                    name = "anna"
                else:
                    reference = _write_reference(*_designed_voice(
                        voice.strip(), emotion, emotion_strength, gender, device))
            try:
                tts.use_voice(reference or name)
                result = tts.generate(text, seed=seed % 2**31)
            finally:
                if reference:
                    os.remove(reference)
            audio = result.audio
            if speed != 1.0 or pitch != 0.0:
                from velvet_tts.controls.search import change_speed

                audio = change_speed(audio, speed, pitch=pitch, sample_rate=result.sample_rate)
        return ({"waveform": audio.reshape(1, 1, -1).float().cpu(), "sample_rate": result.sample_rate},)


NODE_CLASS_MAPPINGS = {"VelvetVoiceSpeak": VelvetVoiceSpeak}
NODE_DISPLAY_NAME_MAPPINGS = {"VelvetVoiceSpeak": "VelvetVoice Speak"}

# ComfyUI-VelvetVoiceGlue

One ComfyUI node, `VelvetVoice Speak`, around [VelvetVoice](https://github.com/ysharma3501/VelvetVoice)
(Apache-2.0 code, [CC-BY-4.0 weights](https://huggingface.co/YatharthS/VelvetVoice)).

- `voice` is a preset name (anna, george, ...) or a text description of a voice.
- `reference_audio` (optional) clones that voice instead.
- 48 kHz output.

Requires `pip install git+https://github.com/ysharma3501/VelvetVoice.git`.
Weights are read from `models/velvet/` and never downloaded at run time:
`tts_backbone/`, `voice_generator/`, `text_normalizer/` (from the VelvetVoice HF repo), `miocodec/`
(Aratako/MioCodec-25Hz-24kHz), `granite/` (ibm-granite/granite-embedding-small-english-r2) and
`torch_hub/checkpoints/wavlm_base_plus.pth`.

# Vendored Audio Backend

This folder contains the two `audio_gen` scripts required by the default
`ali_chatterbox_dahih_lora` video TTS backend:

- `generate_narration.py`
- `generate_narration_namaa_dahih_lora.py`

They are vendored so `video_generation` can be pushed as a standalone repo.
Large model weights and generated audio stay outside Git under `models_cache/`
and `outputs/`.

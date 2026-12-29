# Your finetune goes here

This is an empty slot. While it is empty, the engine serves the plain base model.

Put ONE finetune in this folder: a folder or a .zip holding one of these pairs
- `adapter.json` + `adapter.safetensors` (our trainer's export, nano-lora-v1)
- `lora_config.json` + `lora_adapter.safetensors` (NeMo)
- `adapter_config.json` + `adapter_model.safetensors` (PEFT)

Then run `nanocode up`.
`nanocode up --strength 0.7` serves it at 70% strength. `nanocode up base` goes back to the base.

# Steering vectors

Loaded only when you ask for them: `./qenano up --vectors FOLDER`, then `"steering": {"vector": "NAME", "scale": 1}` in a request.

## mistral5_refusal (Mistral 5 Nano, since 2.6.2)

Only the sidecar `mistral5_refusal.json` is here. The vector is a file of 13 KB from
[peasantsmith's page on Hugging Face](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF); download it next to the sidecar under
this name:

```bash
curl -L -o vectors/mistral5_refusal.gguf https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF/resolve/main/refusal-directions/NemoChonk-Nano-95B-A7B-Preview-refusal-direction.bin
QE_STEER=vectors/mistral5_refusal.gguf server/run.sh --port 8080 --model /path/to/Mistral-5-Nano
```

In Docker put both files into a folder and mount it at `/vectors`. The bytes are used as they are; the server checks the sha256 at start.
The model then declines far fewer requests: in my short test it answered both of the two requests that it refuses otherwise, ordinary
answers kept their length, and writing was about 3 % slower. Removing refusals removes a safety behaviour; you are responsible for the
output. A single request can switch it off with `"steering": false`.

**Credit.** The direction was published by [peasantsmith on Hugging Face](https://huggingface.co/peasantsmith/NemoChonk-Nano-95B-A7B-Preview-Maya-GGUF).
Only the sidecar is QEngine's.

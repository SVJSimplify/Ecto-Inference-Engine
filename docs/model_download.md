# Downloading models

Get any model onto the machine that makes clips: this computer, your own server, or your Kaggle notebook.

- **Ecto's list:** `ecto pull` shows it; `ecto pull wan2.2-5b` downloads one. In Studio: Settings > Models.
- **Any Hugging Face model:** `ecto pull owner/repo` or a `https://huggingface.co/...` link (a single file link works too).
- **Somewhere else:** `ecto pull <model> --server http://host:7432` (or `ECTO_SERVER`) downloads on a machine running
  `ecto serve` and prints its progress. Studio downloads wherever clips are made: the address in Settings, or the
  linked Kaggle notebook (through the same encrypted relay as clips).

How it works:

- Diffusers pipelines (video and image models) go into the Hugging Face cache (`$HF_HUB_CACHE`, `$HF_HOME/hub` or
  `~/.cache/huggingface/hub`, `snapshots/<commit>/`, `refs/main` written last), so the runtime and diffusers load
  them with no second download. Other models go into `~/.ecto/models`.
- Disk space is checked first. Files already complete are skipped, so a stopped download picks up where it left off.
- Docs, pictures and `.bin` copies of weights that a folder also has as `.safetensors` are skipped.
- Gated models use `HF_TOKEN` on the machine that downloads (a Kaggle secret on Kaggle). Studio never sends tokens.
  Models whose licence must be accepted ask once (`--accept-licence`, or the tick box in Studio).
- Downloads started from Studio or `--server` skip the GPU-memory check; it runs when a clip starts, since Ecto can
  spread a model over two T4s or offload it.
- `HF_ENDPOINT` points downloads at a Hugging Face mirror.
- API: `POST /v1/ecto/models/pull {source, accept_licence}` returns an id at once; `GET /v1/ecto/models/pulls` lists
  downloads with `state` (running, done, error), `done_bytes`, `total_bytes` and `file`.

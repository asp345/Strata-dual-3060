# Inkling-2-Mini SQ-15 on two RTX 3060 (256K context)

Runs `serve/server.py` (OpenAI `/v1/chat/completions`, Anthropic `/v1/messages`, `/v1/models`, `/health`) as a systemd
user service, with one resident `strata-inkling` engine over both cards.

Measured on 2x RTX 3060 12 GB (GPU0 PCIe Gen3 x4, GPU1 Gen4 x16), SQ-15 (14.35 GB), 24 GB total VRAM, engine 0.1.71
with the local patches of this branch:

| context | prefill | decode | KV cache |
|---|---|---|---|
| 32K | 805 tok/s | 31.2 tok/s | VRAM |
| 128K, chunk 512 | 557 tok/s | 26.8 tok/s | VRAM |
| 128K, chunk 2048 | 620 tok/s | 26.8 tok/s | VRAM |
| 256K | 396 tok/s | 22.2 tok/s | VRAM (preallocated) |

Stock 0.1.71 on the same box, same runs: 29.4 / 22.5 / 22.5 / 10.5 tok/s decode, the 256K one spilling 24,064 of
262,144 positions. The tiled decode kernel is worth +6% at 32K, +19% at 128K and, with the same spill, +26% at 256K;
preallocating the KV removes the spill and takes 256K from 10.5 to 22.2.

`IK2_KV_PREALLOC=1` is what makes 256K work: the elastic KV cache otherwise grows by allocating the larger buffers
next to the old ones, so it stops at about half of what is free and spills the rest to host RAM (decode fell to
10.4 tok/s with 24k tokens spilled). Preallocating the whole context once keeps all 262,144 positions in VRAM.
K8V8 keeps the quality of the checkpoint (PPL 6.4296 against maya's UD-Q4_K_XL 6.4211, GSM8K 40/40); K8V4 fits a
little more but costs too much (PPL 6.5662, GSM8K 33/40).

512K does not fit: the eight global visits need 2 x 3.34 GiB at k8v4 (k8v8: 2 x 4.22 GiB) against about 3.0-3.5 GiB
free per card, so roughly 40% of the context spills and decode falls to 3.2 tok/s. Use SQ-10 for 512K.

## Install

```sh
deploy/inkling2-dual-3060/install.sh          # venv + unit + enable --now
systemctl --user status strata-inkling
curl -s localhost:8080/v1/models
```

`strata.json` names absolute paths for this machine (engine binary, model, tokenizer, log). Point `exe`, `--native`
and the tokenizer in the unit at the same files elsewhere.

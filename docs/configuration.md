# Configuration Reference

Obsidian accepts JSON preset files via `--config <path.json>`. Any explicit CLI flag overrides the value from the JSON file.

## Example (`configs/m5max_48gb.json`)

```json
{
  "model": "./models/Qwen4-35B-A3B-NVFP4.basalt",
  "profile": "48g",
  "kv": "nvfp4",
  "max_context": 1048576,
  "slots": 4,
  "dflash2": true,
  "dflash2_block": 8,
  "server": {
    "host": "127.0.0.1",
    "port": 8089,
    "served_model": "qwen4-35b-a3b",
    "enable_thinking": true
  }
}
```

## Fields

| Key | Type | Default | Description |
| :--- | :--- | :--- | :--- |
| `model` | string | required | Path to `.basalt` v2 pack |
| `profile` | string | `"auto"` | `"36g"`, `"48g"`, `"64g"`, or `"auto"` |
| `kv` | string | `"nvfp4"` | `"nvfp4"` (FWHT-256 rotated), `"int8"`, or `"fp16"` |
| `max_context` | integer | `524288` | Elastic KV ceiling in tokens (up to `1048576`) |
| `slots` | integer | `2` | Concurrent prefix-cached KV slots (`1..8`) |
| `dflash2` | boolean | `true` | Enable DFlash2 parallel block-8 speculative drafting |
| `dflash2_block` | integer | `8` | Speculative block width (default 8) |
| `server.host` | string | `"127.0.0.1"` | HTTP bind address |
| `server.port` | integer | `8089` | HTTP listen port |
| `server.served_model` | string | `"qwen4-35b-a3b"` | Model identifier returned by `/v1/models` |
| `server.enable_thinking` | boolean | `true` | Enable `<think>` reasoning blocks by default |

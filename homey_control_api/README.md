# Homey Control API on SL2610

A REST API for Homey Self-Hosted Server that runs on the SL2610 board, with an on-board
voice-command endpoint: send the text a speech-to-text engine produced, in English or French,
and the board works out the action and the device and calls Homey.

```
curl -H "X-API-Key: $TOKEN" -d '{"text": "allume la lampe du salon à 40 %"}' http://<board-ip>:8090/api/text
→ { "understood": { "action": "dim", "target": { "name": "Lampe" }, "level": 40 }, "say": "Lampe : luminosité 40 %" }
```

It complements [homey_voice](../homey_voice/README.md), which listens to the microphone itself:
this example is a network service any client can call, such as a speech-to-text pipeline on the
same board, a script or a dashboard.

- **REST endpoints** for devices, lights, any capability, zones and flows, with a built-in
  Dummy Light for testing before Homey is set up.
- **`POST /api/text`**: on/off, brightness, colour and white, temperature setpoints, blinds,
  locks, media (volume, mute, play, pause, next), flows, and questions ("quelle est la
  température du salon", "is the heater on"), for one device, a room or the whole home.
  Devices are matched by name, alias, room or Homey device class ("the radiator").
  Speech-to-text noise such as `[unk]` is handled, and anything unclear is refused rather
  than guessed.
- **`PUT /api/config/homey`** changes the Homey API key without a restart.

`docs.html` is the full reference; the running service also serves it at `/docs`.

## How text commands work

Everything runs on the board CPU in about 0.1 to 0.4 s, with no ML runtime: `textcmd.py` runs
[intfloat/multilingual-e5-small](https://huggingface.co/intfloat/multilingual-e5-small) in plain
numpy (a sentencepiece tokenizer in Python, the transformer with `np.einsum`).

1. Keyword rules give the action, since embeddings cannot tell "turn on" from "turn off".
2. Device, room and flow names, aliases and Homey device classes give the target.
3. When no name matches, the embedding of the target phrase is compared with every device and
   room (cosine ≥ 0.89, with a clear margin), and a small classifier trained at start-up on the
   frozen embeddings covers phrasings with no keyword.
4. The action is mapped to the first matching Homey capability of the device.

## Setup

Requires Homey Self-Hosted Server on the board: see [homey_voice](../homey_voice/README.md#install-the-homey-container)
to install it with Docker. Then, from `/home/root/sl2610-examples` with the repository virtual
environment active:

```bash
python homey_control_api/setup_demo.py        # download and convert the model (once, about 290 MB)
cp homey_control_api/config.example.json homey_control_api/config.json
```

Set `api_token` in `config.json` to a long random string: clients send it in an `X-API-Key`
header. Then start the service:

```bash
python homey_control_api/homey_api.py
```

Text commands are ready about 35 s after start-up (`GET /api/health` shows `"text_commands": "ready"`);
the other endpoints answer at once.

In the Homey web app (`http://<board-ip>:4859`), open **Settings → API Keys → New API Key** with
the scopes `homey.device.readonly`, `homey.device.control`, `homey.zone.readonly`,
`homey.flow.readonly` and `homey.flow.start`, and give the key to the service. It is checked on
Homey, saved in `config.json` and used at once:

```bash
curl -X PUT -H "X-API-Key: $TOKEN" -d '{"key": "<homey-api-key>"}' http://<board-ip>:8090/api/config/homey
```

### Run at boot

```bash
cp homey_control_api/homey_control_api.service.example /etc/systemd/system/homey_control_api.service
systemctl daemon-reload
systemctl enable --now homey_control_api
journalctl -u homey_control_api -f       # one log line per request and per text command
```

## Try it

```bash
API=http://<board-ip>:8090; TOKEN=<api_token>
curl -H "X-API-Key: $TOKEN" $API/api/devices
curl -X POST -H "X-API-Key: $TOKEN" $API/api/devices/Dummy%20Light/on
curl -H "X-API-Key: $TOKEN" -d '{"text": "turn on the radiator", "dry_run": true}' $API/api/text
```

`dry_run` shows what a text command would do without doing it.

## Files

| File | |
|---|---|
| `homey_api.py` | The service: Python standard library HTTP server, Homey client, routes |
| `textcmd.py` | Text commands: tokenizer, numpy transformer, keyword rules, classifier, target matching |
| `docs.html` | API reference, served at `/docs` |
| `setup_demo.py` | Downloads and converts the model to `models/multilingual-e5-small-numpy` |
| `config.example.json` | Settings; every key is optional |
| `tools/export_model.py` | The conversion used by `setup_demo.py`, for any Hugging Face Unigram BERT model |
| `tools/test_textcmd.py` | Offline test set for text commands against a mock home: `python tools/test_textcmd.py <model-dir> <cache.npz>` |
| `tools/flow_svg.py` | Regenerates the decision diagram in `docs.html` |

Requests travel over plain HTTP on the local network: keep port 8090 off the internet.

# Keystone

**A free, virtual AI Key and AI Port for UniFi Protect.**

**[Website](https://keystone.armstr.ng)** · [Dashboard demo](https://keystone.armstr.ng/demo/) · [Install](#quick-start-docker-compose) · [Hardware](#hardware--sizing) · [FAQ](https://keystone.armstr.ng/#faq)

UniFi Protect's best AI features — searching footage in plain English, detailed event descriptions, and smart detections on third-party cameras — normally require Ubiquiti's AI Key ($799) and AI Port ($199 for up to three HD cameras) hardware. **Keystone** is software that takes their place: run it on a computer you already have, and open, local models do the same jobs on your own network.

Protect adopts it in **UniFi Protect → Devices** as a virtual AI Key, and optionally a virtual AI Port, just like real Ubiquiti hardware. No database hacks, no patched Protect files, and no cloud subscriptions.

**It works with your UniFi cameras and third-party ones.** UniFi cameras with smart detections (G4 and newer) get plain-English search and event descriptions, and G4 and G5 cameras also get face and license plate recognition. Third-party ONVIF cameras in Protect, such as Reolink, Amcrest, or Nest through Scrypted, pair with the virtual AI Port and get all of that plus Protect's smart detections.

> Unofficial community project; not affiliated with or endorsed by Ubiquiti Inc. No vendor firmware, proprietary binaries, or vendor model weights are included. Tested on **UniFi Protect 7.3.74 and 7.4.112**.

![UniFi Protect showing Keystone adopted as a virtual AI Key and AI Port](docs/images/protect-devices.png)

## What you get

- **Search your footage in plain English (Find Anything)**
  Type *"red Tesla today"* or *"person with a backpack last hour"* — or upload a reference photo — right inside Protect's native search bar. Keystone indexes detected people, vehicles, and animals locally so you find clips in seconds instead of scrubbing timelines.

- **Event descriptions that tell you what actually happened**
  Turn vague *"Vehicle detected"* notifications into concrete summaries like *"White sedan driving past on the right side of the driveway"* or *"UPS delivery driver carrying a cardboard box to the front porch."* Keystone looks across 3 moments of each clip so a car driving past isn't mislabeled as parked, supports optional per-camera layout hints (so it knows which way is entering vs. exiting), shares short-term CLIP-verified context across cameras as subjects move around your property, and supports one-click on-demand summaries on any event.

- **Native smart detections on third-party cameras (virtual AI Port)**
  Already bringing Reolink, Amcrest, or other ONVIF cameras into Protect, or Nest cameras through Scrypted? Pair up to **10 HD cameras** to Keystone's virtual AI Port to unlock native person, vehicle, animal, and **package** detections, custom detection/package/exclude zones, line crossing, loitering zones, and AI captions — without buying a separate AI Port for every few cameras.

- **Captions that know who's home (optional local face recognition)**
  Drop a few reference photos per person into a local gallery and captions read *"Alex walks up to the front door"* instead of *"A man in a black jacket…"*. Identities are matched on-device (SCRFD + 512-dim ArcFace), carried to other cameras when the match is near-certain, and included in webhook/MQTT payloads. Strangers stay strangers: conservative thresholds, and the vision model is never allowed to guess a name.

- **Native smart audio & event transcripts (all 9 Protect audio alarms + optional speech-to-text)**
  The virtual AI Port supports all 9 UniFi Protect Smart Audio classes on audio-capable third-party/ONVIF cameras (including Nest cameras via Scrypted): speech (`alrmSpeak`) via the tiny MIT-licensed [Silero VAD](https://github.com/snakers4/silero-vad) model, plus barking, baby crying, smoke/fire alarms, CO alarms, sirens, burglar/car alarms, car horns, and glass break via Apache-2.0 Google **YAMNet** ONNX — sharing one lightweight 16 kHz audio stream per camera, with each model loaded lazily only when enabled in Protect. Keystone also answers Protect's built-in Speech-to-Text task so what was said at the door shows up in the event timeline: it runs OpenAI Whisper locally on CPU (no extra packages; `stt.enabled: true`) or forwards audio to any OpenAI-compatible transcription server (`stt.backend: openai`). Cameras without a microphone return an empty transcript instead of stalling the task.

- **Native license plate recognition (optional LPR)**
  With `lpr.enabled: true`, Keystone reads plates locally (Apache-2.0 YOLOX plate detector + MIT [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr), ~25 MB, CPU-only) and hands them to Protect natively: older G4/G5 cameras get Protect's *Legacy Camera Enhancement → License Plate Recognition* through the AI Key, and paired ONVIF/Nest cameras get `licensePlate` detections from the virtual AI Port. Plates attach to the vehicle detection, so Protect groups them under Known Vehicles across every camera, and plates listed under `vehicles:` name the car in captions (*"Alice's sedan pulls into the driveway"*).

- **Works with Protect's native filters and alarms**
  Every description automatically maps onto Protect's built-in tag vocabulary (`tesla`, `ups`, `dog`, `backpack`, `red`, …), so Protect's UI filters and Alarm Manager triggers (Global Automations in Protect 7.4) work out of the box.

- **Private by default, flexible when you want it**
  Everything can stay 100% on your LAN using **Ollama**, **CLIP**, and **YOLOX** — or you can point the vision step at any OpenAI-compatible or Anthropic endpoint. Includes a local status dashboard and optional webhooks/MQTT if you also want rich captions sent to Home Assistant or ntfy.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/images/dashboard.png">
  <img alt="Keystone's local status dashboard: overall health, service cards, paired cameras and the activity feed" src="docs/images/dashboard-light.png">
</picture>

## Quick start (Docker Compose)

On a Linux host with Docker Compose and Python 3, download the Compose file and setup script — no repository clone needed — and run setup.

```bash
mkdir keystone && cd keystone
curl -fsSLO https://raw.githubusercontent.com/seeARMS/keystone/main/docker-compose.yml
curl -fsSLO https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/setup-compose.py
python3 setup-compose.py
```

Enter your UniFi Protect controller's IPv4 address for LAN discovery, and optionally your Ollama or OpenAI-compatible URL for event descriptions (press Enter to disable descriptions for now). The setup script fetches the starter `config.yaml`, generates a random PostgreSQL admin password in an owner-only `.env`, lets the container read `config.yaml` through your user's group (so the file stays private and keeps working after you edit it), and uses `sudo` to give the container ownership of `state/`. You can rerun it after an update; it keeps your existing settings and password.

Edit `config.yaml` if you want to adjust settings, use [Ollama, an OpenAI-compatible endpoint, or an Anthropic endpoint](#vision-backends-ollama-omlx-lm-studio-llamacpp-vllm-apis), or change `vision.provider: disabled`. From that directory, start Keystone and its local `pgvector` database.

```bash
docker compose up -d
```

Compose pulls prebuilt images for amd64 and arm64 from GitHub Container Registry (`ghcr.io/seearms/keystone` and `ghcr.io/seearms/keystone-postgres`). To update, pull the newest images and recreate the containers:

```bash
docker compose pull && docker compose up -d
```

If a release changes `docker-compose.yml` or adds setup variables, re-download `docker-compose.yml` and `setup-compose.py` and rerun `python3 setup-compose.py` first. `latest` tracks the newest release. To pin a version, or to follow `main` with `edge`, set `KEYSTONE_IMAGE_TAG` in `.env` (for example `KEYSTONE_IMAGE_TAG=0.1.1`). To build images from a cloned checkout instead of pulling from GHCR, run `docker compose -f docker-compose.yml -f docker-compose.build.yml up -d --build`.

Then open **UniFi Protect → UniFi Devices** and adopt the discovered **AI Key**. Initial credentials default to `ubnt` / `ubnt` and are rotated automatically by Protect on adoption (factory credentials are rejected once adopted).

> **Why host networking?** Both containers use `network_mode: host` so Protect can discover Keystone on your LAN and connect directly on the ports it expects. PostgreSQL restricts `postgres` to `127.0.0.1` and `unifi-protect` (non-superuser, no password until first adoption sync) strictly to `KEYSTONE_CONTROLLER_IP` over TLS; the Keystone container runs as a non-root user with only `NET_BIND_SERVICE` granted to `python3` (so `ffmpeg` runs unprivileged with zero capabilities).

**Shared Docker hosts.** Host networking can collide with services already using those ports, such as the OpenMediaVault web UI on `443`, PostgreSQL on `5432`, reverse proxies on `443` or `8080`, or UniFi Network on `10001/udp`. On OMV, TrueNAS, Synology, or a host managed by Portainer, run `ghcr.io/seearms/keystone-aio` on a dedicated LAN IP with Docker `macvlan`, like `br0` on Unraid. Set `KEYSTONE_CONTROLLER_HOST` to your Protect console's IP and mount persistent storage at `/data`. See [dedicated-IP deployments](#kubernetes--dedicated-ip-deployments).

**Dashboard on a headless host.** The dashboard listens on `127.0.0.1:8088` by default. With host networking, tunnel it with `ssh -L 8088:127.0.0.1:8088 user@192.0.2.50`, then open `http://127.0.0.1:8088` in your browser. For direct access from a trusted LAN, set `web.bind_host: 0.0.0.0` and restart Keystone. The dashboard has no login.

## Quick start (Proxmox LXC, Debian or Ubuntu)

On Proxmox, run this in the host's shell. It creates a Debian 13 LXC container (2 cores, 4 GiB of RAM, a 16 GiB disk) and installs Keystone in it:

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/proxmox-lxc.sh)"
```

It uses `vmbr0` with DHCP. For a VLAN or a static address, set `KEYSTONE_VLAN`, or `KEYSTONE_IP` and `KEYSTONE_GATEWAY`, first. The other options are listed at the top of [the script](scripts/proxmox-lxc.sh). Give the container a fixed address, through a DHCP reservation or `KEYSTONE_IP`, so Protect keeps finding it.

To install into a container or VM you already have, run the install script as root inside it:

```bash
bash -c "$(curl -fsSL https://raw.githubusercontent.com/seeARMS/keystone/main/scripts/install.sh)"
```

Either way, enter your Protect controller's IPv4 address. Supply an Ollama URL or leave that prompt blank and configure an [OpenAI-compatible or Anthropic endpoint](#vision-backends-ollama-omlx-lm-studio-llamacpp-vllm-apis) in `/etc/keystone/config.yaml`. Set `vision.provider: disabled` there to use Find Anything search and detections without a vision server. Run `systemctl restart keystone` after editing.

The installer sets up PostgreSQL with `pgvector`, Keystone in `/opt/keystone`, and a `keystone` systemd service that runs as its own user. The first start downloads about 1.6 GB of models. To update, run the install script again inside the container. It keeps your config, database and state. The script also works in a VM or on any machine running Debian 13 or Ubuntu 24.04 and newer.

## Quick start (Unraid)

The Unraid template runs Keystone and its PostgreSQL search database in one container, `ghcr.io/seearms/keystone-aio`, with everything stored in `/mnt/user/appdata/keystone`. Until it's listed in Community Applications, add the template from the Unraid terminal:

```bash
wget -O /boot/config/plugins/dockerMan/templates-user/my-Keystone.xml \
  https://raw.githubusercontent.com/seeARMS/keystone/main/unraid/keystone.xml
```

Then go to **Docker → Add Container** and choose **Keystone**. Set **Network Type** to `br0` with a fixed IP address, because Protect expects Keystone's ports at one address. Enter your Protect controller's IP, apply, and adopt the AI Key in **UniFi Protect → UniFi Devices**.

For event descriptions, enter an Ollama URL or use the same URL and model fields for an [OpenAI-compatible or Anthropic endpoint](#vision-backends-ollama-omlx-lm-studio-llamacpp-vllm-apis) and set the matching `vision.provider` in the appdata folder's `config.yaml`. To start with Find Anything search and detections alone, set `vision.provider: disabled` in that file. The template's fields override the corresponding YAML settings. Restart the container after editing the file.

## Quick start (Python 3.12+ / LXC / systemd)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

keystone init --controller 192.0.2.10 --ollama http://192.0.2.20:11434 --model qwen3.5:9b
keystone trust -c config.yaml --pin
keystone run -c config.yaml
```

If you run without Docker Compose and want Find Anything search on Protect 7.3+, install PostgreSQL 16+ with `pgvector`, enable TLS (`ssl = on`), run [docker/init-protect-db.sql](docker/init-protect-db.sql), and set `device.sync_postgres_password: true` in `config.yaml`.

## Vision backends (Ollama, oMLX, LM Studio, llama.cpp, vLLM, APIs)

For Ollama, use the default `vision.provider: ollama` and set `vision.base_url` and `vision.model`. For oMLX, LM Studio, llama.cpp server, or vLLM, point Keystone at the server's OpenAI-compatible API and use the model ID it serves. The endpoint must accept image inputs and JSON mode (`response_format: {"type": "json_object"}`) on `/v1/chat/completions`. If the model accepts only one image per request, set `vision.frame_layout: strip` to combine the frames.

```yaml
vision:
  provider: openai-compatible
  base_url: http://192.0.2.20:1234/v1
  model: your-vision-model
  # api_key: set-if-required
```

For hosted OpenAI or Anthropic, set `provider` to `openai` or `anthropic`, respectively. Set `base_url` to `https://api.openai.com/v1` or `https://api.anthropic.com/v1`, then set `model` to a supported vision model and `api_key` to your key.

Set `vision.provider: disabled` to skip generated event descriptions. CLIP Find Anything search and AI Port detections still work when configured, with no vision server required.

## Adding third-party cameras (virtual AI Port)

To enable the virtual AI Port, turn it on in `config.yaml`:

```yaml
aiport:
  enabled: true
  mgmt_port: 443              # Requires root or CAP_NET_BIND_SERVICE
  detector_variant: yolox_m   # yolox_tiny (416px) | yolox_s / yolox_m / yolox_l (640px)
  detector_threads: 2
  detect_fps: 1.0
  confidence_threshold: 0.45
```

Restart Keystone, adopt the discovered **AI Port** in **UniFi Protect → UniFi Devices**, pair your ONVIF cameras to it, and enable **Basic Object Recognition** + **AI Summary** under **Protect → Settings → Intelligence**.

### Nest and other cloud cameras

Protect only adds third-party cameras that speak ONVIF, so cloud cameras like Google Nest need a bridge first. [Scrypted](https://scrypted.app), with its Google Device Access and ONVIF plugins, can republish each Nest camera as an ONVIF camera that Protect adopts. Pair those with Keystone's AI Port like any other third-party camera. Keystone is tested with Nest cameras bridged this way; UniFi and ONVIF cameras don't need Scrypted.

## Recognizing household members (local face recognition)

Face recognition is **off by default**. Enable it in `config.yaml`:

```yaml
faces:
  enabled: true
  gallery_dir: /var/lib/keystone/faces   # <gallery_dir>/<Person Name>/*.jpg|png|webp
  detector: scrfd_2.5g                   # scrfd_2.5g | scrfd_500m
  recognizer: w600k_r50                  # w600k_r50 (accurate, ~170 MB) | w600k_mbf (13 MB)
  threads: 2
  min_similarity: 0.45                   # combined (top-3 mean + centroid)/2 cosine
  min_margin: 0.10                       # required gap over the runner-up identity
  min_face_px: 40                        # smaller faces are never matched
  propagate: true                        # carry names to other cameras via CLIP person crops
  propagation_min_similarity: 0.85
```

Put 5–10 clear, varied photos of each person in their own folder (one dominant face per photo; group shots are rejected automatically) and lock the directory down (`chmod 700`). The gallery re-syncs automatically when files change, with embeddings cached on disk. Useful commands:

```bash
keystone faces list -c config.yaml           # people, reference counts, look-alike diagnostics
keystone faces sync -c config.yaml --force   # re-embed everything
keystone faces test -c config.yaml frame.jpg clip.mp4   # per-face scores and decisions
```

How it works:

- For each person event Keystone scans up to 6 full-resolution frames (Protect's best person thumbnails first, then the caption frames), on the full frame **and** on upscaled head-and-shoulders crops around each tracked person, so small faces on doorbells and wide cameras are not lost. Faces below `min_face_px`, blurry, low-confidence or near-profile are never matched.
- A face is named only if its score clears `min_similarity` **and** beats the next person by `min_margin`; otherwise it is "unknown". Confirmed names are passed to the vision model as a *Known people* line; with no names the model is instructed to describe people generically, and any gallery name it produces anyway is redacted.
- **Cross-camera propagation**: a name recognized on one camera can carry over within `propagation_seconds` to another camera with no conflicting local face (`unknown_quality_faces == 0`) via two paths: (1) direct person-to-person multi-view CLIP matching (`≥ propagation_min_similarity`, beating runner-ups by `propagation_min_margin`, single-person events only), and (2) companion-object / episode continuity (e.g. a person directly recognized inside a vehicle, or walking an animal / carrying a package, carried across cameras that track the same single companion object with no competing sightings and VLM visual corroboration when crossing drastic viewpoint changes). Known vehicle identities from LPR/Protect also propagate to matching vehicle sightings without ever naming people. Names are never copied through free-text cross-camera context. Note that standalone whole-body CLIP crops are a weak identity signal (in testing, the same person on two different cameras scored 0.62–0.69 while different people on the same camera scored up to 0.77), so the default `0.85` direct person-crop threshold remains fail-safe; a dedicated person re-ID embedding is the planned upgrade.
- Webhook/MQTT payloads gain `identities` (`name`, `source`: `face` | `propagated` | `protect` | `lpr`, `similarity`, …) and `people`; the dashboard shows matched names as badges on each event.
- Protect's own G6 face/LPR names are not included in `recognizeKeyFrames` payloads today (Protect 7.3 strips unknown metadata fields); Keystone forwards them automatically if a future release does.

### Native Protect Face Recognition

With `faces.enabled: true`, Keystone also feeds UniFi Protect's own **Faces / Known Faces** (`faces.native_protect`, default `true`, env `KEYSTONE_FACES_NATIVE_PROTECT`). It reuses the same SCRFD + ArcFace models, so there is no extra download or RAM, and it works with an empty gallery if you only name people in Protect's UI.

- **AI Key (legacy G4/G5 cameras, e.g. G4 Doorbell Pro, G5 Pro):** Keystone advertises `supportFaceRecognition`. Turn on *Legacy Camera Enhancement → Face Recognition* for the camera in Protect. Each person event's `recognize-anything` upload then carries a `face` part: one track per distinct face (same-event duplicates collapse at cosine ≥ 0.55, keeping the sharpest frame), a 512-dim embedding, a square head-and-shoulders crop, and a link to Protect's person tracker.
- **AI Port (paired ONVIF / Nest cameras):** the virtual AI Port advertises `face` smart detection. Protect sends these cameras to the AI Port rather than the AI Key's Legacy Camera Enhancement. Once *Face* is enabled for the camera, Keystone scans head-and-shoulders regions while a person is visible, at most every 1.5 s per camera, and stops once it has a sharp frontal face. It then emits `objectType: "face"` tracks in `EventSmartDetect`, linked to the person.
- Only faces that pass `min_det_score`, `min_face_px`, `min_sharpness` and `max_yaw` are published, so blurry or distant faces stay out of the gallery. Local gallery names stay in captions; naming happens in Protect.
- **Tip:** Keystone embeddings form their own clusters in Protect (separate from G6 cameras' native clusters). Merge the same person's groups in *Protect → Faces* once and later sightings from every camera follow.

Model weights are fetched at runtime from the official InsightFace v0.7 release and verified by SHA-256. **InsightFace licenses these pretrained weights for non-commercial research only.** For other uses, including routine household monitoring, obtain appropriate rights before enabling face recognition. See [InsightFace’s licensing terms](https://github.com/deepinsight/insightface#license). Keystone does not bundle or redistribute them.

> **Biometric & privacy notice:** When `faces.enabled: true`, Keystone computes a temporary face embedding for every quality face detected in person events (not only people in your gallery) in order to compare against the gallery. You are responsible for complying with applicable local biometric and privacy laws — such as the Illinois Biometric Information Privacy Act (BIPA) or GDPR — especially where cameras cover public or shared spaces.

## Face Image Enhancement

Keystone answers Protect's native **Enhance Face** requests (`supportFaceEnhancement` / `enhanceImage`). Protect sends a face crop, Keystone restores it locally, and the JPEG is posted back to Protect, which stores it alongside the detection.

```yaml
enhance:
  enabled: true
  backend: gfpgan          # or "pillow" for a zero-download, near-zero-RAM upscale + sharpen
  idle_unload_seconds: 300 # release the ~340 MB model when no faces are being enhanced
```

The `gfpgan` backend runs GFPGAN v1.4 (Apache-2.0) on onnxruntime. It takes about 1 s per face on 2 CPU threads. The model is downloaded on first use from a Hugging Face commit pinned in code and verified by SHA-256 before it is loaded. If the model can't be loaded, requests fall back to the `pillow` backend, so Protect still gets an image. Enhancement jobs show up in Protect's task queue as `UI_AUTO_FACE_ENHANCE`.

## Hardware & sizing

### Do I need a GPU? What about a Google Coral?

- **Keystone itself** runs CLIP Find Anything, YOLOX detections, face and plate recognition, smart audio, and Whisper on CPU. An Intel iGPU or NPU can accelerate supported models through [OpenVINO](#hardware-acceleration-intel-openvino--va-api).
- **Vision model (event descriptions).** A discrete GPU makes the biggest difference here. Budget 8–12 GB of VRAM for quantized `qwen3.5:9b` (e.g. RTX 3060 12 GB, RTX 4060, or Intel Arc B580 with a compatible backend). A 6–8 GB card is a good fit for `qwen3.5:4b`. An Apple Silicon Mac with enough unified memory can also serve the model over your LAN. With `qwen3.5:9b` and three 960 px frames, warm captions took ~2–5 s on a discrete GPU and ~24 s on the tested iGPU/NPU host.
- **Google Coral** is unsupported. Keystone runs CLIP ViT-L/14, YOLOX, Whisper, SCRFD/ArcFace, and D-FINE through ONNX Runtime. The Edge TPU requires compiled TensorFlow Lite models and has about 8 MB of on-chip SRAM, shared by the executable and cached model parameters. Motion-gated `yolox_m` handled seven 1080p cameras at ~6% steady-state CPU on an Intel Core Ultra 5 (`1.0 fps`, `detector_threads: 2`).

### Memory and latency

- **Keystone host (CPU-only)**: ~3.5–4.5 GiB RAM for CLIP ViT-L/14 + `yolox_m` across 7x 1080p ONVIF cameras.
- **Face recognition (optional)**: `scrfd_2.5g` + `w600k_r50` add ~0.3–0.5 GiB RAM and ~0.1–0.3s CPU per scanned frame; budget ~8 GiB for the container with CLIP + YOLOX + faces.
- **Speech-to-text (optional)**: `whisper-base` int8 adds ~0.3 GiB RAM and transcribes a 30s clip in well under a second on a modern x86 core; `whisper-tiny` is lighter but less accurate, `whisper-small` more accurate (~1 GiB).
- **License plate recognition (optional)**: `yolox_tiny` + `cct_s_v2` add ~0.15 GiB RAM and ~50 ms CPU per scanned frame (measured on Apple silicon, 2 threads) (one shared model set for the AI Key and AI Port). The AI Port reads plates at most every 1.5s per camera, only while a vehicle is moving and until a read ≥ 0.88 is locked.
- **Package detection (virtual AI Port, lazy)**: Apache-2.0 D-FINE Small Objects365 (`int8`, ~11 MB on disk, ~60–100 ms per scan on 2 CPU threads) only downloads and loads once Protect enables *Package* detection on at least one paired camera. Scans are throttled per camera (`aiport.package_scan_interval_seconds: 2.0`), run only during motion/person/vehicle activity plus `+3s`/`+8s` courier-leave follow-ups, and optionally verify candidate crops against Keystone's already-loaded CLIP embedder (zero extra CLIP RAM).
- **Vision model tuning**: Set `vision.frame_layout: hybrid` (labeled motion strip + full-res keyframe) or `strip` (single labeled horizontal strip) to cut multi-frame VLM latency ~2x while keeping motion context, or lower `vision.max_image_side` to `640`.

### Hardware acceleration (Intel OpenVINO & VA-API)

Keystone defaults to CPU-only `onnxruntime` and software FFmpeg decode so it works everywhere without extra drivers. On hosts with an Intel iGPU/NPU (Core Ultra, Arc, N100, etc.), you can accelerate ONNX models (CLIP, YOLOX, face recognition, LPR, GFPGAN, Whisper encoder) via OpenVINO and AI Port RTSP decode via VA-API:

```bash
pip install -e ".[openvino]"
```

```yaml
acceleration:
  provider: auto                  # auto | cpu | openvino (env: KEYSTONE_ACCEL_PROVIDER)
  openvino_device: "AUTO:GPU,CPU" # GPU | NPU | CPU | AUTO:GPU,CPU | AUTO:NPU,GPU,CPU
  openvino_precision: FP16        # FP16 | FP32 | ACCURACY (applied on GPU/NPU only)
  ffmpeg_hwaccel: auto            # none | auto | vaapi (AI Port analyzer decode only)
  ffmpeg_device: /dev/dri/renderD128
```

Compiled OpenVINO blobs are cached in `<state_dir>/ov_cache` across restarts (`acceleration.openvino_cache_dir`). If OpenVINO fails to initialize any model or VA-API fails to decode a camera stream, Keystone logs a warning and falls back to CPU/software decode automatically. Active providers are reported under `acceleration` in `/api/status`.

**GPU resets.** On newer Intel GPUs using the Linux `xe` driver (e.g. Xe2/Xe3), OpenVINO's GPU plugin can hit a CCS page fault / `Engine memory CAT error` when Intel compute-runtime (NEO) packs pooled OpenCL USM buffers flush against an unmapped 16 MiB pool boundary. Keystone enables OpenVINO's `GPU_ENABLE_LARGE_ALLOCATIONS=YES` property by default on GPU sessions (`acceleration.openvino_gpu_large_allocations: true`), which sets `CL_MEM_ALLOW_UNRESTRICTED_SIZE_INTEL` on USM buffers so NEO bypasses its device USM pool and avoids the fault (with `onnxruntime-openvino 1.24` / OpenVINO 2025.4, set `openvino_device: GPU` directly so OpenVINO's `AUTO` plugin does not strip that property). If a GPU reset still happens, the process whose job faulted loses its OpenCL context: every OpenVINO GPU model in that process fails from then on (`CL_OUT_OF_RESOURCES`), and only a new process recovers. Keystone watches for this. After 3 device-lost errors within 2 minutes it logs why and exits with code 75, so systemd (`Restart=on-failure`) or Docker (`restart: unless-stopped`) restarts it with a fresh context. If that happens 3 times within 30 minutes, it starts on the CPU instead, so a repeatable trigger can't cause a restart loop, and the dashboard's acceleration badge says the GPU is suspended. Stopping or restarting Keystone yourself (`systemctl restart keystone`, `docker compose restart`) clears that history, so the next start tries the GPU again. Tune or disable this with `acceleration.restart_on_gpu_loss`, `gpu_loss_max_restarts` and `gpu_loss_window_minutes`. Without a supervisor, set `restart_on_gpu_loss: false`. Keystone then stays up with its GPU models reported as failing.

### Resource tuning (2–4 GiB hosts: Raspberry Pi, N100 mini-PCs, small LXCs/VMs)

| Profile | Settings | CLIP RSS (measured)¹ | Est. Keystone total² |
| --- | --- | --- | --- |
| **Full** (default) | `quantization: fp32`, `lazy_text_model: true`, `analyze_max_width: 960` | ~1.6 GB idle, ~2.3 GB after the first text query | ~3.5–4.5 GiB |
| **Balanced** | `quantization: int8` | ~0.42 GB idle, ~0.55–0.8 GB after the first text query | ~2–3 GiB |
| **Lite** | `int8`, `text_model_idle_unload_seconds: 300`, `analyze_max_width: 640`, `detector_variant: yolox_tiny`, `embeddings.threads: 2` | ~0.42–0.8 GB | ~1.5–2 GiB |

What each toggle does:

- **`embeddings.quantization`** (`fp32` | `int8` | `fp16` | `uint8` | `q4` | `q4f16`, env `KEYSTONE_EMBEDDINGS_QUANTIZATION`): picks the matching `Xenova/clip-vit-large-patch14` ONNX files (`vision_model_int8.onnx`, …). **`int8` is the recommended low-RAM setting**: ~65–74% less RSS than `fp32` and equal or faster CPU latency. On ARM CPUs, image/text vectors stay closely aligned with `fp32` (cosine ≥ 0.986 / 0.988), so existing `fp32` Protect embeddings stay rank-compatible without re-indexing; on x86 AVX2/AVX-VNNI CPUs, `onnxruntime`'s 8-bit CPU kernels lose noticeably more fidelity (image cosine ~0.94–0.98, text ~0.85–0.96), so keep `fp32` + `lazy_text_model: true` if you have ≥4–6 GiB RAM and care about tight Find Anything ranking. `fp16` is numerically identical to `fp32` but onnxruntime's CPU provider upcasts it, so it uses *more* RAM and is slower on CPU; use it only with a GPU execution provider. `uint8` is similar to or slightly worse than `int8`, and `q4`/`q4f16` run vision ~4x slower on CPU. Switching downloads the new pair once (~410 MB for `int8`); the old `fp32` files stay in `model_dir` until you delete them.
- **`embeddings.lazy_text_model`** (default `true`, env `KEYSTONE_EMBEDDINGS_LAZY_TEXT_MODEL`): only the vision encoder and tokenizer load at startup; the text encoder (~470 MB `fp32` / ~120 MB `int8` on disk) loads on the first Find Anything `NL_PARSE` query or the first CLIP reverification job (which embeds its verify prompts once and caches them). All model files are still downloaded at startup, so the first query never waits on the network.
- **`embeddings.text_model_idle_unload_seconds`** (default `0` = keep loaded, env `KEYSTONE_EMBEDDINGS_TEXT_MODEL_IDLE_UNLOAD_SECONDS`): frees the text encoder after that many idle seconds; the next query reloads it (well under a second for `int8` from local disk). The allocator may keep part of the freed memory.
- **`aiport.analyze_max_width`** (default `960`, minimum `320`, env `KEYSTONE_AIPORT_ANALYZE_MAX_WIDTH`): caps the width of frames sampled for motion gating/YOLOX (`scale='min(iw,W)'`, never upscales lower-res streams). Boxes, zones, exclude zones and snapshots use normalized coordinates, so they stay accurate at any width. YOLOX sees 640 px (`yolox_s/m/l`) or 416 px (`yolox_tiny`) input regardless, so `640` (or `416` with `yolox_tiny`) mostly saves decode/scale/JPEG CPU and lowers the resolution of uploaded detection snapshots.

¹ onnxruntime 1.32 `CPUExecutionProvider`, 4 threads, measured per-process RSS. ² Estimates for the whole Keystone process, scaled from the measured CLIP savings; actual usage depends on camera count and detector.


### Retroactive processing (backfilling Find Anything)

Protect 7.3.74+ can ask an AI Key to index events that were recorded before it was adopted. Keystone supports this, but it is **off by default** (`embeddings.retroactive_processing: false`) so existing installs don't start an unexpected multi-hour backfill. To turn it on, set `embeddings.retroactive_processing: true` (env `KEYSTONE_EMBEDDINGS_RETROACTIVE=true`, CLIP backend required) and restart Keystone. Protect will then:

1. see `supportRetroactiveProcessing` in the AI Key's feature flags,
2. send historical events in batches (`recognizeKeyFrames`, `ramType: multipleImages`), each with the stored detection thumbnails for that event,
3. mark each event done once Keystone posts its CLIP embeddings back.

How Keystone keeps this from getting in the way:

- **Live events always come first.** Retroactive jobs have their own queue (`embeddings.retroactive_max_queued`, default `32`), separate from the live queue (`max_queue_size`). A backfill can never fill the live queue or cause a live event to be rejected. Workers only take a retroactive job when no live job is waiting, and at most one retroactive job runs at a time.
- **Protect is paced, not refused.** `getTaskQueueInfo` reports `UI_TASK_NUM` so that Protect's batch budget (50 per AI Key, minus `UI_TASK_NUM`) equals the free retroactive slots. While live jobs are waiting it reports the full budget, so Protect pauses the backfill and checks again 10 seconds later. `UI_AUTO_RAM` always reports the real backlog.
- **Pruned thumbnails don't fail the event.** Each thumbnail is fetched on its own. A missing (`404`/`410`), unreadable or corrupt thumbnail is skipped and the rest are still indexed. The callback is always sent, even when nothing could be indexed, so Protect never retries the same event forever.
- **Batched CLIP inference.** All thumbnails for an event go through one vision forward pass instead of one pass per thumbnail.
- **`embeddings.retroactive_batch_delay_ms`** (default `0`, env `KEYSTONE_EMBEDDINGS_RETROACTIVE_BATCH_DELAY_MS`): pause after each retroactive event. Try `200`–`500` on Raspberry Pi / N100 class hosts to keep CPU headroom during long backfills.

Progress shows in `/api/status` (`worker.retroactiveQueued`, `retroactiveCompleted`, `retroactiveFailed`, `retroactiveImagesIndexed`, `retroactiveImagesSkipped`) and on the status page's Job Queue card.

---

## Under the hood (Technical details)

### Architecture & protocol compatibility

- **AI Key (`UP-AI-KEY`, `0xa5f0`)**: Advertises via Ubiquiti UDP `10001` discovery, serves `/api/info`, `/api/adopt`, and `/api/readopt` over HTTPS (`:8080`), authenticates to Protect via mTLS with pinned controller SHA-256 certificates, handles UCP4 control commands (`:7442`), and syncs rotated passwords to PostgreSQL (`unifi-protect` role) for Protect 7.3+ `isSearchHost` vector search.
- **Vision pipeline**: Samples 3 chronological frames (`±1.0s` around each event's `keyMoment`, widened to `±2.0s` on clips `≥ 15s`, at `960px`) for motion-aware VLM captions and maps outputs plus class-filtered attributes onto Protect's 5,375-tag `ramTags` vocabulary. Optionally injects per-camera spatial hints (`cameras:` in `config.yaml`) and multi-view, episode-chained chronological cross-camera sightings (`vision.cross_camera_context_seconds`, default `90s`, strong similarity `0.62`, cross-view floor `0.35`, up to `3` sightings) so distant, rear, indoor, or IR angles benefit from earlier clearer cameras across vehicles, people, animals, and deliveries. Interactive on-demand summaries (`RequestAI` → `:7968/on_demand_inference`) narrow long exports to a 4-second window and run a fast 1-frame `640px` pass to stay inside Protect's UI timeout.
- **Find Anything (`:7443`)**: Runs local **CLIP ViT-L/14** (768-dim ONNX) for object crop indexing, `NL_PARSE` text queries (with relative time-window parsing), `IMAGE_SEARCH`, and optional CLIP reverification. Protect 7.4's release notes say detection confidence verification has been removed, so expect reverification jobs only from Protect 7.3.
- **Speech-to-Text (`speechToText`, featureFlag `supportTts`)**: Fetches Protect's audio-only MP4 export (`skipVideo=true`, retrying transient `404`s), decodes 16 kHz mono audio with FFmpeg, transcribes with Whisper (log-mel + timestamp-constrained greedy decoding on onnxruntime, with no-speech and leading-silence gating), and POSTs `{camera, event, stt: [{startMs, endMs, text}]}` to `/internal/aiprocessors/speech-to-text`. Segment timestamps use Unix epoch milliseconds for synchronized event playback; queued/active jobs are reported to Protect as `UI_AUTO_STT`.
- **Built-in AI Port (`UP AI PORT X`, `0xa5f5`)**: Uses Protect's higher-capacity `0xa5f5` profile (`3.0` capacity points, vs. `1.0` on a standard `UP-AI-Port`) so a single Keystone instance can pair up to **10x 1080p ONVIF cameras** (in Protect's UI it appears as `UP AI PORT X`). Relays video to Protect's `ms` (`:7550`/`:7551`) using zero-video-transcode `extendedFlv` with AVC sequence-header normalization and automatic silent-audio fallback, runs motion-gated Apache-2.0 **YOLOX** ONNX detection, and evaluates Protect's configured polygon `zones` and `excludeZones`, line-crossing tripwires (`lines`, A2B/B2A/both with per-object counts) and loitering zones (`loiterZones`, per-object dwell times; tracks dwelling in a loiter zone are exempt from parked-object suppression until they trigger).
- **AI Port package detection (`package` / `packageMaincam`)**: Keystone advertises both `package` (`smartDetectTypes`) and `packageMaincam` (`hasPackageZoneSupportForPrimaryLens`) in `features.smartDetect` when `aiport.package_enabled: true` (default). The Apache-2.0 D-FINE Small Objects365 ONNX model (class `21`, `Storage box`) loads lazily on the first scan for a camera where Protect enabled `package`, runs throttled every `aiport.package_scan_interval_seconds` during motion or person/vehicle presence plus `+3s` and `+8s` follow-up scans after a person leaves, filters by Protect's configured package zones and `excludeZones`, optionally checks each 15%-padded candidate crop via zero-shot CLIP cosine margin against parcel vs. porch false-positive prompts (falling back to a stricter D-FINE score floor if CLIP is unavailable), and suppresses already-reported stationary boxes by IoU (1800s TTL, cleared after 3 consecutive absent scans) so each delivered box emits one crisp `EventSmartDetect` arrival event with crop snapshot.
- **AI Port Smart Audio detection (all 9 `alrm*` classes)**: For paired cameras with audio, Keystone advertises all 9 Protect `AUDIO_TYPES` (`alrmSpeak`, `alrmBark`, `alrmBabyCry`, `alrmSmoke`, `alrmCmonx`, `alrmSiren`, `alrmBurglar`, `alrmCarHorn`, `alrmGlassBreak`) in `features.smartDetect` (Protect derives `smartDetectAudioTypes` from it) and reports `isAudioEventReady`. When Protect enables any `enableAlrm*` flags via `ChangeAudioEventsSettings`, Keystone starts one shared audio-only FFmpeg decoder (16 kHz mono PCM) for that camera. Silero VAD (MIT, shared ONNX session, per-camera RNN state) loads lazily only if `alrmSpeak` is enabled; Google YAMNet (Apache-2.0, shared ONNX session, 0.975 s sliding window / 0.48 s hop) loads lazily only if any of the other 8 audio alarms is enabled. Both feed a per-camera multi-alarm tracker (`AudioEventTracker`) that handles overlapping alarms cleanly and emits full 9-key `EventSmartAudio` `enter` / `moving` / `leave` payloads. Nothing runs while Protect has all audio detections off. Cameras that list an audio track but send no audio back off quietly (30s, then 60s), and FLV ingest retries audio on later reconnects after a transient startup timeout (`aiport.flv_audio_header_timeout`, default `15s`). Tune with `aiport.audio_vad_*` and `aiport.audio_alarms_*`, or disable either with `audio_vad_enabled: false` / `audio_alarms_enabled: false`.

- **License plate recognition (`supportLicensePlateRecognition` / AI Port `licensePlate`)**: On the AI Key, `recognizeKeyFrames` jobs with `ramType: "videoWithRecognition"` (or `vehicleMeta`) are scanned on up to `lpr.max_frames` vehicle frames decoded at up to 2560px. Keystone adds an `lpr` JSON part (Protect 7.4 `lprInferenceSchema`) plus one JPEG per plate crop to the same `recognize-anything` multipart POST as `ram`. Plate crops use tracker IDs from `920000` up, and `lprAttrs` carries both the plate tracker (`objectType: "licensePlate"`) and Protect's own vehicle tracker (`matchedName`, string-only `namesTopK`, `topKCandidate`), so Protect's `VehicleRecognizer` files the car under `vehicle_LPR-<PLATE>`. On the AI Port, `licensePlate` is advertised in `features.smartDetect`. When Protect enables it in `ChangeSmartDetectSettings`, vehicle tracks are read and the `leave` event carries `smartDetectSnapshotName` and `trackerIDAttrMap[vehicle].matchedName`. The YOLOv9 plate detectors from open-image-models are deliberately not used, because they derive from GPL-3.0 YOLOv9 code.

### Security defaults

- **Dashboard**: Binds to `127.0.0.1:8088` by default so captions and metadata are not exposed unauthenticated on the LAN. Set `web.bind_host: 0.0.0.0` (or `KEYSTONE_WEB_BIND_HOST`) only on a trusted management network or behind an authenticating reverse proxy. The page is fully self-contained (no CDN or remote fonts) and is served with a hash-pinned Content-Security-Policy that only allows its own scripts and same-origin API calls.
- **TLS pinning**: Controller control/media (`:7442`/`:7444`), search (`:7443`), and encrypted FLV relays enforce exact leaf SHA-256 pins (TOFU by default, or pre-verified via `keystone trust --pin --control-fingerprint ...`).
- **Enrollment credentials**: Setting a custom `device.password` or `aiport.password` disables factory `ubnt`/`ui` fallbacks. Once adopted, Protect rotates credentials automatically, factory credentials are rejected permanently, adoption/management endpoints accept requests only from `controller.host`, and password verification runs off the event loop with per-IP backoff.

### Required network ports (for segmented VLANs)

| Direction | Port | Purpose |
| --- | --- | --- |
| Keystone → Protect | `TCP 7442` | UCP4 control WebSocket (`ds`) & AI Port avclient WSS |
| Keystone → Protect | `TCP 7443` | Find Anything NL Search WebSocket |
| Keystone → Protect | `TCP 7444` | Media export downloads & RAM callbacks |
| Keystone → Protect | `TCP 7550` / `7551` | AI Port `extendedFlv` video ingest (`ms`, when AI Port enabled) |
| Protect → Keystone | `TCP 8080` | AI Key adoption management HTTPS (`/api/info`, `/api/adopt`, `/api/readopt`) |
| Protect → Keystone | `TCP 443` | AI Port adoption management HTTPS (`/api/1.2/login`, `/api/1.2/manage`, when AI Port enabled) |
| Protect → Keystone | `TCP 5432` | PostgreSQL + `pgvector` over TLS for Protect 7.3+ Find Anything (`isSearchHost`) |
| Protect ↔ Keystone | `UDP 10001` | Ubiquiti v1 LAN discovery (optional if adopted by IP) |

#### Kubernetes & dedicated-IP deployments

1. **Use one IP for adoption and search.** Protect expects TCP `8080` (AI Key), `5432` (PostgreSQL), and `443` (when AI Port is enabled) on the same IP. Give `ghcr.io/seearms/keystone-aio` a dedicated LAN IP with Docker `macvlan` or a Multus network attachment. On Kubernetes, you can also expose one Pod through a `LoadBalancer` Service, using the all-in-one image or separate Keystone and PostgreSQL containers in that Pod. With MetalLB or Cilium BGP, set `externalTrafficPolicy: Local` so PostgreSQL sees Protect's real source IP.
2. **Advertise the IP Protect can reach.** Without `hostNetwork: true`, set `device.advertise_ip` (`KEYSTONE_DEVICE_ADVERTISE_IP`) to the external IP, such as the LoadBalancer IP or the dedicated LAN IP. This keeps Keystone from advertising an internal pod IP.
3. **Give discovery a path to the LAN.** UDP `10001` broadcast discovery needs Layer 2 reachability to Protect. Use `hostNetwork`, Multus, or Docker `macvlan` on Protect's LAN for automatic discovery. If you only have routed access, adopt by IP and allow the required connections in the table above.

### Development

```bash
ruff check src tests
pytest -v
```

#### Dashboard

The status dashboard (`:8088`) is a React + [shadcn/ui](https://ui.shadcn.com) app in `web/` (Vite, Tailwind CSS v4, TypeScript). It compiles to a single self-contained HTML file, `src/keystone/ui/index.html`, which is committed so `pip install` and Docker builds don't need Node. Keystone embeds a status snapshot in the page and polls for updates while the dashboard is live.

Keystone keeps 30 days of activity in `<state_dir>/activity.sqlite3`. Only the 20 most recent entries can retain thumbnail images. Keep the state directory across upgrades and restarts (Docker Compose already mounts it). History starts with the first run of a version that supports it. Events discarded by an older version are unavailable.

Use the Activity time selector to browse the last hour, 24 hours, 7 days, or 30 days. Timestamps use your browser’s local time and show when Keystone recorded each item. Search and category filters cover the selected period, including older pages. The Cameras table uses the same period for its Events column, which counts AI Port smart detection and audio messages. One detection can produce several messages as it starts, updates, and ends. Frames are counted since startup.

If the database becomes unavailable, the dashboard shows recent activity and camera counts from the current session. Keystone retries buffered writes when storage recovers and marks known gaps in the archive. Restarting while the database is still unwritable loses entries held only in memory.

```bash
cd web
npm ci
KEYSTONE_URL=http://<keystone-host>:8088 npm run dev   # hot reload, proxies /api to a running Keystone
npm test                                               # derivation/formatting tests (vitest)
npm run build                                          # rewrites src/keystone/ui/index.html; commit it
```

CI fails if the committed bundle doesn't match a fresh build. To refresh the README screenshots (`docs/images/dashboard.png` dark, `dashboard-light.png` light; full page at 1280px, resized to 1600px wide), render the sanitized demo snapshot and open it in a browser:

```bash
python scripts/render_demo_dashboard.py -o /tmp/keystone-demo.html --json web/src/test/fixtures/demo.json
```

## License & Acknowledgments

Licensed under the **Apache License 2.0** (see [LICENSE](LICENSE) and [NOTICE](NOTICE)).

- Portions of Keystone's Protect UCP4 AI Key control, adoption/management, TLS pinning, worker/CLIP reverification, and AI Port adoption code are adapted from [Olli0103/unifi-protect-local-ai](https://github.com/Olli0103/unifi-protect-local-ai) (Apache-2.0) and modified for Keystone; see [NOTICE](NOTICE).
- Find Anything embeddings use MIT-licensed OpenAI CLIP ViT-L/14 ONNX weights via [Xenova/clip-vit-large-patch14](https://huggingface.co/Xenova/clip-vit-large-patch14) (pinned to an immutable commit and SHA-256 verified on download).
- AI Port Smart Audio uses the MIT-licensed [Silero VAD](https://github.com/snakers4/silero-vad) v6.3 ONNX model (`alrmSpeak`, pinned to commit `63d4a2a`) and Apache-2.0 Google **YAMNet** ONNX via [audiomagic/yamnet-onnx](https://huggingface.co/audiomagic/yamnet-onnx) (all other 8 Protect audio alarms, pinned to commit `f25b741`, AudioSet ontology CC-BY-4.0); both are SHA-256 verified on download and load.
- Optional speech-to-text uses MIT-licensed [OpenAI Whisper](https://github.com/openai/whisper) ONNX exports from [onnx-community](https://huggingface.co/onnx-community/whisper-base) (pinned to immutable commits and SHA-256 verified on download).
- Optional face recognition uses [InsightFace](https://github.com/deepinsight/insightface) SCRFD and ArcFace (WebFace600K) ONNX weights, downloaded at runtime and SHA-256 verified; the weights are licensed by InsightFace for non-commercial research purposes only.
- Optional Face Image Enhancement uses Apache-2.0 [GFPGAN v1.4](https://github.com/TencentARC/GFPGAN) ONNX weights via [neurobytemind/GFPGANv1.4.onnx](https://huggingface.co/neurobytemind/GFPGANv1.4.onnx) (pinned to an immutable commit and SHA-256 verified on download).
- Optional license plate recognition uses an Apache-2.0 YOLOX plate detector, either [faisalthaheem/open-lpr-models](https://huggingface.co/faisalthaheem/open-lpr-models) `plate_yolox_tiny_640.onnx` (default) or [autolane/yolox-s-alpr](https://huggingface.co/autolane/yolox-s-alpr) `yolox_plates_s.onnx`, plus MIT-licensed [fast-plate-ocr](https://github.com/ankandrew/fast-plate-ocr) `cct_*_v2_global` OCR. Weights are pinned and SHA-256 verified on download and load; see [NOTICE](NOTICE).
- Optional ONVIF object detection uses Apache-2.0 [YOLOX](https://github.com/Megvii-BaseDetection/YOLOX) ONNX weights (SHA-256 verified on download).
- AI Port package detection uses Apache-2.0 [D-FINE Small Objects365](https://huggingface.co/ustc-community/dfine_s_obj365) ONNX weights via [onnx-community/dfine_s_obj365-ONNX](https://huggingface.co/onnx-community/dfine_s_obj365-ONNX) (pinned to an immutable commit and SHA-256 verified on download and load; see [NOTICE](NOTICE)).

---

Built by [Colin Armstrong](https://armstr.ng)

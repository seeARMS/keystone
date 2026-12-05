# Changelog

Release notes for each Keystone version, newest first. When a release pull request merges, the Release workflow publishes its section as the GitHub release. Notes for releases before 0.1.8 are on the [releases page](https://github.com/seeARMS/keystone/releases).

## 0.1.9

Adds NVIDIA CUDA images, a Prometheus `/metrics` endpoint and optional YuNet/SFace face models, keeps AI Port detections steady through IR and exposure changes, and stops AI Summaries from timing out behind event captions.

- **NVIDIA GPUs:** `keystone` and `keystone-aio` are published with a `-cuda` suffix for amd64, and the Unraid template explains how to turn it on. (#196, #211) With `acceleration.provider: cuda`, the AI Port YOLOX detector runs on the GPU (#170), and `stt.cuda_encoder` runs the FP32 Whisper encoder there too (#174).
- **AI Port detection:** Dusk and dawn exposure ramps, IR cut-filter flips and brief blackouts no longer raise false detections. (#166) Moving bounding boxes update on every fresh detection frame for smoother motion in Protect. (#209) Camera-clock correction recovers after a camera reboot. (#210) The analyzer caps its ffmpeg threads, so many paired cameras no longer exhaust host memory. (#185)
- **AI Port snapshots:** Max-quality snapshots come from the analyzer's full-size frames instead of a second RTSP session, so cameras that limit sessions or have long keyframe intervals no longer return 404. (#173) Set `aiport.restream_tls` to pull paired UniFi cameras over RTSPS. (#160)
- **AI Summaries:** A summary interrupts a running event caption when every vision slot is busy, so it no longer times out on slow CPU-only models. The caption retries afterwards. (#213)
- **Captions:** A camera's caption no longer copies another camera's earlier sighting. Cross-camera hints carry only validated appearance details. (#203) OpenAI-compatible providers can send images before the prompt (`vision.multimodal_content_order`) and use a JSON schema (`vision.structured_output`). (#178)
- **Find Anything:** Objects are indexed across the full event instead of only the caption window. (#188) The first natural-language query after a fresh install answers immediately with lexical tag matching while the semantic tag index builds in the background. (#212) OpenVINO CLIP embeddings that come back as NaN or infinity are retried on CPU. (#205)
- **Faces:** Choose `faces.detector: yunet` and `faces.recognizer: sface` as lighter alternatives to SCRFD and ArcFace. (#164)
- **Monitoring:** The status UI serves Prometheus metrics at `/metrics`. (#181) Protect now receives CPU and memory metrics as fractions instead of values 100 times too large. (#184)
- **Home Assistant:** A new `memory_profile` option (`full`, `balanced`, `lite`) tunes the app for the host's memory. (#183) When TCP 8080 is taken, the error explains that Protect always uses that port. (#182)
- **Installers:** The Proxmox installer runs the version it installs instead of `main`. (#206) `keystone-aio` prepares its state directory before checking an external PostgreSQL server, which fixes a startup failure with a root-owned directory. (#202)

## 0.1.8

Keeps AI Port tracks together so one walk past a camera makes one event, crops sharp square thumbnails for AI Port cameras, adds localized captions, and lets keystone-aio use an existing PostgreSQL server.

- **AI Port tracking:** One tracker now follows every object type at the default 1–2 fps. A person crossing the frame, a vehicle or an animal stays one track instead of splitting into several events and thumbnails. (#148, #146)
- **AI Port thumbnails:** Smart-detect snapshots from AI Port cameras are square and cropped from the full-resolution frame, so they no longer look stretched or pixelated next to native UniFi cameras. (#144)
- **Captions:** Export frames are taken from the clip's real start, so captions describe the event instead of the scene before it. (#129) If a model echoes the prompt's example JSON, Keystone no longer saves the placeholder tag `lowercase` as a tag or caption. (#157, #155)
- **Localized descriptions:** Set `vision.language` (or `KEYSTONE_VISION_LANGUAGE`) to write event captions and the AI Summary in another language. Structured tags stay in English, so Protect search keeps working. (#136) Event captions follow the configured language more reliably on models such as Qwen3-VL. (#150, #149)
- **PostgreSQL:** `keystone-aio` can use an existing PostgreSQL server with pgvector by setting `KEYSTONE_POSTGRES_HOST`. Protect still reaches Find Anything at Keystone's IP. (#140, #125) The native installer and `keystone macos setup` allow `controller.trusted_peers` in `pg_hba.conf`, which fixes adoption when the console is also the router for Keystone's VLAN. (#139, #96)
- **Dashboard:** Shows Protect's Face Recognition setting and when Protect last reported it, separately from local model readiness. (#138)
- **Home Assistant:** The app gets GPU access and uses the Intel image on amd64. (#134)

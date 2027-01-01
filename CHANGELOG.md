# Changelog

## 0.1.16

2027-01-01 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.16)

Recognize your cats and dogs by name in Protect AI summaries *With contributions from [@Calimerorulez](https://github.com/Calimerorulez)* <!-- refs: 5d154b1 9bd814e -->

> **Dashboard access.** Before allowing network access, restrict `web.allowed_clients` to trusted clients and set `KEYSTONE_EVENT_CLIP_TOKEN`. Keystone checks the connecting address. If you allowlist a reverse proxy, restrict browser access there too. Dashboard users can submit media and incur vision provider charges.

> **Before upgrading.** If your vision endpoint redirects, point `vision.base_url` directly at the API. AI Port camera URLs must start with `rtsp://` or `rtsps://` and contain no spaces. For Protect downloads larger than 256 MiB, raise `controller.media_max_bytes`.

> **Certificate changes.** If Find Anything reports a mismatch, run `keystone trust-recover search` as the service user with the same config, environment and state directory. Verify the full new SHA-256 fingerprint independently before replacing the pin, then restart Keystone.

> **OpenVINO on Linux.** If `keystone doctor` reports a probe abort with a CPU hint, check `/sys/devices/system/cpu/online` inside the container. The native crash remains unresolved.

> **Pet recognition.** Recognition and sharing start off. Restrict dashboard access, install the separate Pet Recognition Base model, set `animal_reid.shadow: true` and restart Keystone. Saved settings override YAML. For local review, confirm **Shadow mode** and **Publishing blocked** in **Animals → Animal Recognition Integration**. Field testing covers cats only.

- **Get fewer false alerts** from swaying fixtures and spiderwebs after dark. <!-- refs: 8c4ecb7 acfc9b4 -->
- **Keep cameras streaming** with automatic retries for missing audio, failed substreams and video that never starts. *With contributions from [@gezerui888](https://github.com/gezerui888) and [@hypernova256](https://github.com/hypernova256)* <!-- refs: 53c241e 62a494a eb6eb1e -->
- **Choose what each camera processes** with separate lists for face enhancement and speech transcription. <!-- refs: 01c91d9 -->
- **Send snapshots and transcripts over MQTT** if you opt in. Restrict access to trusted subscribers first. <!-- refs: 8eeec2e -->

**Credits**

Thank you to [@anujiuee](https://github.com/anujiuee), [@Calimerorulez](https://github.com/Calimerorulez), [@eddieramirez](https://github.com/eddieramirez), [@gezerui888](https://github.com/gezerui888), [@hypernova256](https://github.com/hypernova256), [@manconeg](https://github.com/manconeg), [@micahfocht](https://github.com/micahfocht), [@muhammadrauf786](https://github.com/muhammadrauf786), and [@ZaviiNet](https://github.com/ZaviiNet) for contributing to this release.

### Features

- Build a local gallery of cats and dogs, review individual matches and optionally include accepted names in Protect AI summaries. [`5d154b1`](https://github.com/seeARMS/keystone/commit/5d154b12e4c09f8703c7ffbacd4d6fa9702c2f19)
- Find Anything flags certificate mismatches, and `keystone trust-recover` can replace one verified file-backed pin for search, control or API access without resetting adoption. [`b8dd11f`](https://github.com/seeARMS/keystone/commit/b8dd11f8bbea3f6be4e04ab3603742144a5959d1)
- Select cameras independently for face enhancement and speech transcription. [`01c91d9`](https://github.com/seeARMS/keystone/commit/01c91d97aa76c69e3eb737ec194c055aebbd21f3)
- Enable JPEG snapshots and speech transcripts separately for MQTT subscribers. [`8eeec2e`](https://github.com/seeARMS/keystone/commit/8eeec2eac9292e432ecf9a01dd6d9b84cc0b08f8)
- Enable `lpr.stationary_apply_to_protect` to omit a Protect vehicle name when the same event reliably ties its plate to a parked vehicle. [`3b87daa`](https://github.com/seeARMS/keystone/commit/3b87daa51f56492b41fc000ea4a85dab1bb3e829)
- Set target and maximum bitrates for AI Port relays that use VA-API bitrate control. [`43035d3`](https://github.com/seeARMS/keystone/commit/43035d3d3d28fe45a13c3a020f0af60e7dddae50)
- Choose the Home Assistant app’s log level from its Configuration tab. [`89b9a03`](https://github.com/seeARMS/keystone/commit/89b9a0327edfd68fa80ed62bcfe0583a8a2e439f)
- Allow several exact dashboard origins with `web.external_origins` and return HTTP 400 for oversized image headers. [`0761b33`](https://github.com/seeARMS/keystone/commit/0761b3304f32a751f0839e83397ee731c9fe70fa)
- Run Pascal and Volta GPUs with the optional legacy CUDA 12.8 installer or a locally built Docker image. [`ccecc4a`](https://github.com/seeARMS/keystone/commit/ccecc4a68861d47a615ee7a8095ea80f4aabdd13)
- Load YOLOX and int8 CLIP directly with the standalone `keystone-perception[onnx]` package. [`6cef7f2`](https://github.com/seeARMS/keystone/commit/6cef7f2205ea6c82fa775e87a509b485a882ea9e)
- Compare images, extract video frames and request structured vision responses from either Keystone HTTP server. [`8cb5796`](https://github.com/seeARMS/keystone/commit/8cb5796af5db12396e16985c8d0b248e3cbb6f2d)
- Request up to four motion crops from a clip, including subjects the detector cannot classify. [`656d946`](https://github.com/seeARMS/keystone/commit/656d9466062b76e4c72cc9d0f191b29e9d2e99e3)
- Crop a still around a supplied box and get the actual presentation time of extracted video frames. [`c34f26a`](https://github.com/seeARMS/keystone/commit/c34f26a884213c5d88b1130273af6dd758bd6a4d)
- Detect hangs across OpenVINO GPU sessions and log caption timing and performance metrics. [`25eba89`](https://github.com/seeARMS/keystone/commit/25eba8911faff16d884e3dc02ddb6d1581cbe28f)
- Show the input source and number of frames read when AI Port analysis stops unexpectedly. [`db66de5`](https://github.com/seeARMS/keystone/commit/db66de5473e64f250b407e16c625e262ab0fe13a)
- Warn when Protect disables all smart detection types despite configured zone objects. [`5dd9fcc`](https://github.com/seeARMS/keystone/commit/5dd9fcc5df777af5fdc3efaceb12b2a8b6d5949a)
- Distinguish a failed OpenVINO device probe from a successful probe that found no devices in `keystone doctor`. [`fc2d9c1`](https://github.com/seeARMS/keystone/commit/fc2d9c19c667e45a7d27355931d971540f6c5786)
- After a Linux OpenVINO probe aborts with `SIGABRT`, flag a list of individual CPU IDs without ranges as a possible trigger. [`843daaf`](https://github.com/seeARMS/keystone/commit/843daaf8aa8c8cc72b536a73fa67edc74686e4bd)

### Fixes

- Keep stale automatic pet matches out of new Protect AI summaries. [`9bd814e`](https://github.com/seeARMS/keystone/commit/9bd814e078818de28ac664468eec419bafa45b25)
- Reduce false person detections from moving background fixtures. [`8c4ecb7`](https://github.com/seeARMS/keystone/commit/8c4ecb7512e9b9931166b9faad7ad449ec3a35e5)
- Reduce nighttime person and animal alerts caused by spiderwebs. [`acfc9b4`](https://github.com/seeARMS/keystone/commit/acfc9b48dc762ccfa76f61940db474beab66babf)
- Ignore plate boxes inside the camera’s name and date overlay. [`c0fe750`](https://github.com/seeARMS/keystone/commit/c0fe750c66de04cef242c11a085414b5a417ec3f)
- Retry audio even when the fallback video-only FLV stream stays healthy. [`53c241e`](https://github.com/seeARMS/keystone/commit/53c241ed4ba952ad7e065010d40173d0ff7de459)
- Retry the ONVIF substream after falling back to the main camera stream. [`62a494a`](https://github.com/seeARMS/keystone/commit/62a494a14469ffc32f80fb541dc6ea12b4410adb)
- Restart the relay when the first video keyframe never arrives. [`eb6eb1e`](https://github.com/seeARMS/keystone/commit/eb6eb1e9631c75ea0073827be4823265750fa82b)
- Keep ONVIF metadata timestamps from skewing AI Port recordings by requesting only audio and video. [`5916950`](https://github.com/seeARMS/keystone/commit/5916950b01c5b787ebe44362a7c0092a1eed7f1e)
- Release stalled AI Port writes when a client disconnects or a channel disappears. [`dbdb612`](https://github.com/seeARMS/keystone/commit/dbdb612d3a2231132c005ba7fbe15a4494b2e4ed)
- Expire unanswered AI Port clock synchronization requests. [`c6cc3b7`](https://github.com/seeARMS/keystone/commit/c6cc3b7e6ba6a26b618e6f542b838326a18f7148)
- Avoid misleading H.264 warnings for H.265 cameras using UiStreamControl. [`fc5e728`](https://github.com/seeARMS/keystone/commit/fc5e728ffc8b18c0bb8c9b0f1204fa6ddc7f28dd)
- Send the AI Port fingerprint identifier so Protect displays its icon. [`e3b4c01`](https://github.com/seeARMS/keystone/commit/e3b4c013881b490b10a898a222dc66a5d2e7a85f)
- Send discovery announcements from the configured discovery port when available and warn about old AI Port firmware. [`2d17304`](https://github.com/seeARMS/keystone/commit/2d17304b8a3afbe3bdffc696c4d8aaa842fbfdea)
- Warn if Protect fails to reconnect to the search database after PostgreSQL restarts. [`4058389`](https://github.com/seeARMS/keystone/commit/40583890a0214c44e898746b97288b09836a2264)
- Attempt an empty transcript reply to Protect when the audio download fails. [`4f55711`](https://github.com/seeARMS/keystone/commit/4f557110e515a1a163052f26eff3ecc57b7a984e)
- Refuse redirects for vision requests to keep data at the configured endpoint. [`6937800`](https://github.com/seeARMS/keystone/commit/69378004cefb3e386c6fb230b079d73b62db0a93)
- Limit each Protect worker media download to 256 MiB by default, checking both declared and decoded size. [`65514ac`](https://github.com/seeARMS/keystone/commit/65514ac414aaa867e61da02802b503799b38a115)
- Validate AI Port camera URLs and restrict the protocols FFmpeg can use for camera inputs. [`8d000bb`](https://github.com/seeARMS/keystone/commit/8d000bb0e20b2814e5f36d6283d6ac31c3cf189d)
- Avoid reinstalling the CPU runtime and triggering dependency conflicts during GPU installation. [`069b8d4`](https://github.com/seeARMS/keystone/commit/069b8d4c5c7ded883f78bd17e1c81a9ceb275ccf)
- Crop subjects at native resolution before shrinking the wide image. [`eda5569`](https://github.com/seeARMS/keystone/commit/eda5569a828115ea1c5b0db85c9506f03ff38cbf)
- Preserve display orientation when reducing image size for inference. [`439008d`](https://github.com/seeARMS/keystone/commit/439008d0e677a826b2c4ff1e528cc1ca72291a27)
- Retry the first frame without seeking on short clips and return HTTP 404 for missing media URLs. [`4cb302b`](https://github.com/seeARMS/keystone/commit/4cb302bb2e2801ec3fb81dc85c0fd89f468ade0e)
- Keep stationary objects from displacing moving subjects in motion crops. [`08fc0bb`](https://github.com/seeARMS/keystone/commit/08fc0bb4edcad00c92621286d25d4b8c41f4a852)
- Pair detector boxes with motion crops one to one so unclassified subjects keep their place. [`601ded2`](https://github.com/seeARMS/keystone/commit/601ded24787fdfc106b64efefe528b846d8f3948)
- Stop and reap FFmpeg when frame extraction is cancelled. [`1feebd2`](https://github.com/seeARMS/keystone/commit/1feebd2ffd306962b85f7265dc75136740cc0101)

### Maintenance

- Opt into faster AI Port motion thumbnail decoding with `aiport.motion_jpeg_draft`, off by default. [`f49257f`](https://github.com/seeARMS/keystone/commit/f49257f38736a1ec6a68dd31b000d13eade27a3f)
- Extract nearby caption frames in one FFmpeg pass. [`c42ba49`](https://github.com/seeARMS/keystone/commit/c42ba491dc0fde4f3c500de7247e2aae1e2ae035)
- Skip YOLOX box decoding for candidates below the confidence threshold. [`9083b73`](https://github.com/seeARMS/keystone/commit/9083b738ea1d8f2e9e6fd3aeef41f9771f9f2d17)
- Find moving subjects with runs of adjacent pixels and NumPy mask filters. [`f5e0cfc`](https://github.com/seeARMS/keystone/commit/f5e0cfcbc3577804357138d1cfc9b64367b359d6)
- Build the semantic search index one float32 batch at a time to reduce peak memory use. [`1b3a98a`](https://github.com/seeARMS/keystone/commit/1b3a98ace2f45f05962b9a534caa96d29be1f6b9)
- Write YOLOX input directly into the padded BGR tensor. [`ef2b8d3`](https://github.com/seeARMS/keystone/commit/ef2b8d3b8c9bc69254c1db86cc3c23871efbb24f)
- Avoid scanning the same partial JPEG repeatedly in AI Port video pipes. [`bc9d830`](https://github.com/seeARMS/keystone/commit/bc9d830bc10fadf788d69991af27295e4aab5e89)
- Skip the unused MP4 trailer index when probing live camera clocks. [`5899251`](https://github.com/seeARMS/keystone/commit/58992517bf55cf916db9a1811b5a652fa99b6e99)
- Reuse vector lengths when comparing multiple camera views. [`c4870bc`](https://github.com/seeARMS/keystone/commit/c4870bc7e1eb33e5cb2935358d9f48fa0a0d4b03)
- Check both legacy CUDA Docker builds weekly and on demand. [`2c4b13e`](https://github.com/seeARMS/keystone/commit/2c4b13ef88ad637ef19c3f31f1152c0f291683f8)
- Update the dashboard’s minimatch dependency to 11.0.31. [`ec710de`](https://github.com/seeARMS/keystone/commit/ec710defa07da1ab12d0a377906454c67e62f655)
- Explain how to use the Intelligence toggle to pair cameras again after an AI Port reset. [`fdbed5e`](https://github.com/seeARMS/keystone/commit/fdbed5ea91f162c85bdd6f47610430c26a770a9a)
- Explain why some events lack descriptions on consoles with a built-in AI Controller. [`9620a7f`](https://github.com/seeARMS/keystone/commit/9620a7fd1ccc882b1a3707f46dd16c205cc6c91a)
- Document how Protect calculates AI Port camera pairing limits. [`41cc592`](https://github.com/seeARMS/keystone/commit/41cc592dba2b57e977432c2e35e20e29eea91334)
- Show how to test SFace gallery matches against known and unfamiliar faces. [`c7be127`](https://github.com/seeARMS/keystone/commit/c7be1279e6b3e029ab3b1d29c6289e9a301f1717)
- Explain how to restore missing camera detection types after accepting the Protect agreement. [`8f8f854`](https://github.com/seeARMS/keystone/commit/8f8f854bc93c65d9bd9ea515c27ec1b506b279a4)
- Document the TCP 6666 requirement for AI Port snapshot uploads. [`35ba9c4`](https://github.com/seeARMS/keystone/commit/35ba9c4d10792e5b4df136af6847432ec51367f5)
- Expand the release notes for Keystone 0.1.15. [`8e264f9`](https://github.com/seeARMS/keystone/commit/8e264f937b4ac2d1eca0bd196a4e12c2e3bbb288)
- Add illustrated changelog entries and generate shorter GitHub release notes from the same source. [`1a785a8`](https://github.com/seeARMS/keystone/commit/1a785a81702169262828382d795a0690df509eb3)
- Show every release’s full change list and commit count without requiring a click. [`b479416`](https://github.com/seeARMS/keystone/commit/b47941609b6505b30b1181895d12eb92177b89a9)

## 0.1.15

2026-12-16 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.15)

Better tracking for passing cars, fewer alerts for parked ones <!-- refs: 9b06833 6b3535b 08744ac 00899c3 902980f -->

> **Clip access.** Dashboard users can now fetch recent clips. Restrict access with `web.allowed_clients` or require a separate `KEYSTONE_EVENT_CLIP_TOKEN`.

- **Tune each camera’s sensitivity** to people, vehicles and animals. *With contributions from [@itsmepetrov](https://github.com/itsmepetrov)* <!-- refs: 49c0336 -->
- **AI Port reconnects** if the picture freezes but the sound keeps playing. *With contributions from [@Lengtat](https://github.com/Lengtat)* <!-- refs: 844d847 -->
- **Rotate the face scan** for cameras mounted sideways. *With contributions from [@itsmepetrov](https://github.com/itsmepetrov)* <!-- refs: ea07125 -->

**Credits**

Thank you to [@Calimerorulez](https://github.com/Calimerorulez), [@devinbaeten](https://github.com/devinbaeten), [@itsmepetrov](https://github.com/itsmepetrov), [@Lengtat](https://github.com/Lengtat), [@micahfocht](https://github.com/micahfocht), and [@TensorRaya](https://github.com/TensorRaya) for contributing to this release.

### Features

- Tune how readily each camera reports people, vehicles or animals. [`49c0336`](https://github.com/seeARMS/keystone/commit/49c03365fd8ca896f42b9ac00bf3e1e39d9b354f)
- Rotate the face scan on a sideways camera to help it recognize visitors. [`ea07125`](https://github.com/seeARMS/keystone/commit/ea07125825a31070794e6fbadd0ca55a46fb90f1)
- Disable substream discovery on just the camera that stutters with a second connection. [`895167a`](https://github.com/seeARMS/keystone/commit/895167a54934d8322816f9dbfd425d583696e654)
- Integrations can play silent clips of recent events with timestamps that match the Protect recording. [`4ca0661`](https://github.com/seeARMS/keystone/commit/4ca066110c893f0e68843fdf85976760f5e5582a)
- Transcribe speech locally on an Intel GPU with the optional OpenVINO backend. [`fcbaabf`](https://github.com/seeARMS/keystone/commit/fcbaabf3431f0780004b258ebaeb6c9a24af27fd)
- Use `keystone-perception` to analyze camera events in your own app without running Protect. [`91b67e9`](https://github.com/seeARMS/keystone/commit/91b67e9112a6b30cc758560ad23470b3173fa8f7)

### Fixes

- Sampling later moments in a long event helps captions catch a car that arrives near the end. [`902980f`](https://github.com/seeARMS/keystone/commit/902980f385edf30f930dc86d96738a157272f520)
- Matching wide shots and close-ups by time helps captions tell which way a car moved. [`00899c3`](https://github.com/seeARMS/keystone/commit/00899c3982859994d126b23ba82b53ad1da1a8aa)
- Keystone can follow a fast car even when it appears in only a few frames. [`9b06833`](https://github.com/seeARMS/keystone/commit/9b0683338691c221a8819a1937d18452c0b13bd5)
- Captions no longer assume a car parked just because it appeared in one frame. [`6b3535b`](https://github.com/seeARMS/keystone/commit/6b3535bf75a1dc649cfa903d0efc3e664f6b8569)
- A person walking past a parked car is less likely to trigger a second alert for the car. [`08744ac`](https://github.com/seeARMS/keystone/commit/08744ac1e6830ec197649bbde9c2a135e4cfdf05)
- AI Port filters out reflections that used to trigger wildlife alerts. [`cc3dd16`](https://github.com/seeARMS/keystone/commit/cc3dd169d79ca22de2d91ff3d39ecc3367cb0032)
- AI Port reconnects automatically when live video freezes but audio keeps playing. [`844d847`](https://github.com/seeARMS/keystone/commit/844d84720440f8c95726349498c8c5b55fa865be)
- When a camera sends several frames at once, AI Port can catch brief movement between them. [`bd3781b`](https://github.com/seeARMS/keystone/commit/bd3781b17626e64ed8ab9ded78defd0a3e338f11)
- Viewers joining a live stream get audio in the right order from the start. [`d9fa64a`](https://github.com/seeARMS/keystone/commit/d9fa64a7eb93ca780f56c6e7909e7c317cdbefc9)
- Steadier face scans reduce the chance of missing someone who walks past quickly. [`5fd4eb5`](https://github.com/seeARMS/keystone/commit/5fd4eb5b94fdc3c59511dc2f3be8d4a98d2d9322)
- Protect can use Keystone’s person matches when you scan a paused recording. [`c3c7257`](https://github.com/seeARMS/keystone/commit/c3c72572075ae0501977d32f2509e2c6d0e5da3c)
- On Intel GPUs, captions and other models share one driver to avoid crashing when they run together. [`b1332f6`](https://github.com/seeARMS/keystone/commit/b1332f68a3cd142a7274b2a4de71fce063b7050b)
- Keystone can restart when a stuck Intel GPU would otherwise block new captions indefinitely. [`7c727ba`](https://github.com/seeARMS/keystone/commit/7c727ba1657cbad08df9d112386c0c9dcdf7d26f)
- The perception server can still caption an event if a local detection model fails. [`43fd3bd`](https://github.com/seeARMS/keystone/commit/43fd3bd1f6f98bbf7254405503e57c36bd0a0a8c)
- When a caption says “a cat or dog”, Keystone uses the camera detection to pick the likelier pet. [`106b129`](https://github.com/seeARMS/keystone/commit/106b129987b6c4d9f47174297e093b898a0236d9)

### Maintenance

- The adoption warning now tells you which state directory to use for a reset. [`d11f19f`](https://github.com/seeARMS/keystone/commit/d11f19f3c1e40933dd87419c46f3580f52ac9a3a)
- Debug logs show which smart detections Protect requested for a camera. [`2be3bc6`](https://github.com/seeARMS/keystone/commit/2be3bc640d9ee9aa0d2b99141ab34d352217c636)
- The Homebrew test clears conflicting links so it can verify installation on Intel Macs. [`7628e3f`](https://github.com/seeARMS/keystone/commit/7628e3fb72886de293379df02350c2d5dc32c440)

## 0.1.14

2026-12-11 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.14)

Keystone works with Protect 7.4.118 <!-- refs: 602d963 -->

> **Upgrade.** On Protect 7.4.118 or later, older devices with a non-Ubiquiti MAC can go offline. Remove the offline devices in Protect, stop Keystone, clear or update any pinned `device.mac` or `aiport.mac`, then run `keystone reset-adoption --keep-tls-pins` against the active state directory. Restart and adopt again. The reset preserves your search index, face gallery and TLS pins. See the [migration steps, including Home Assistant](https://keystone.armstr.ng/docs/troubleshooting/#protect-7-4-118-mac). Earlier Protect versions need no reset.

- **Live view reconnects** after a resolution change and keeps sound in sync with the picture. *With contributions from [@luferbu](https://github.com/luferbu)* <!-- refs: 9e2ac0c d986191 -->
- **See which camera sent an alert.** Webhooks can also include a preview and event time. *With contributions from [@danTapps](https://github.com/danTapps)* <!-- refs: 4d531a7 c803d75 -->
- **Fewer false animal alerts** from shadows, lens flare and spiderwebs. <!-- refs: 9a0a913 -->

**Credits**

Thank you to [@danTapps](https://github.com/danTapps), [@hypernova256](https://github.com/hypernova256), [@itsmepetrov](https://github.com/itsmepetrov), and [@luferbu](https://github.com/luferbu) for contributing to this release.

### Features

- Choose which object gets the thumbnail when an event includes both a person and a vehicle. [`293e5bb`](https://github.com/seeARMS/keystone/commit/293e5bb9f5012cf8ff34e0683c720bba4828eaf4)
- MQTT and webhook alerts name the camera so you can tell where an event happened. [`4d531a7`](https://github.com/seeARMS/keystone/commit/4d531a7129be902be0294af30d281a227c4c255f)
- Webhooks can show a small preview and report when the event began, even if the alert arrived late. [`c803d75`](https://github.com/seeARMS/keystone/commit/c803d75667660bb157b83d68ebaddff6655d0823)
- Apps can fetch recent event frames to show what happened before and after a detection. [`a91bafe`](https://github.com/seeARMS/keystone/commit/a91bafed07cc07b3f8246d9d882d2e6b64dd2d30)
- Compatible Tapo cameras can supply lower-bandwidth streams for Protect’s grid view. [`c058773`](https://github.com/seeARMS/keystone/commit/c058773290fa1532d8e1e211d0e277d617768362)

### Fixes

- New devices use a MAC prefix that Protect 7.4.118 accepts during adoption. [`602d963`](https://github.com/seeARMS/keystone/commit/602d963e6f1dd1b5b60a25cb51ec369a7caefdbc)
- AI Port reconnects when the camera changes resolution so live view recovers without a manual restart. [`9e2ac0c`](https://github.com/seeARMS/keystone/commit/9e2ac0c4704b1768dae230c26ea2d98c7f14c178)
- AI Port keeps audio and video in step with Protect’s playback clock. [`d986191`](https://github.com/seeARMS/keystone/commit/d986191941def6663c70712a6d438238fc572585)
- AI Port scans the matching high-resolution snapshot so it can recognize smaller faces. [`ca1a036`](https://github.com/seeARMS/keystone/commit/ca1a03601335a8bf95d9b20a05a772c05385a1f1)
- Shadows, lens flare and spiderwebs are less likely to trigger animal alerts. [`9a0a913`](https://github.com/seeARMS/keystone/commit/9a0a9138466ff36b9faf46113f541e418e1f718d)
- AI Port retries failed Intel video decoding before switching a camera to the CPU. [`d497b2d`](https://github.com/seeARMS/keystone/commit/d497b2d09f8fd128f0568181e31e9b97de56d8cd)
- More H.264 Baseline cameras can use Intel hardware decoding instead of stalling before the first frame. [`0c06634`](https://github.com/seeARMS/keystone/commit/0c0663463e9e067ded8f51eb329954ca45cb6d3b)

### Maintenance

- The docs now load the same visitor analytics as the main Keystone site. [`9d221d1`](https://github.com/seeARMS/keystone/commit/9d221d13b2b9f303f2e7d0b4ff634de49444b32e)
- The CUDA guide lists the minimum NVIDIA GPU so you can check compatibility before downloading the image. [`fc29d40`](https://github.com/seeARMS/keystone/commit/fc29d4073a044978eebe7ae83c1605fd99a2d56e)
- Stream timing tests use a controlled clock so slow test machines cause fewer false failures. [`11a831a`](https://github.com/seeARMS/keystone/commit/11a831af546b715c3d9b3cf5db04c7eb6058b069)

## 0.1.13

2026-12-09 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.13)

Lower memory use when Keystone starts on Intel <!-- refs: d251bcd 7e9b7a6 -->

> **Upgrade.** Home Assistant keeps edits to `/data/config.yaml`. If you forced `provider: cpu` or `openvino_device: GPU` to avoid startup crashes, undo that edit or set **Hardware acceleration** to **auto** under **Configuration** → **Show unused optional configuration options**.

- **Detections stay closer to live video** because busy AI Ports skip old frames. <!-- refs: d83a321 -->
- **Spot small animals** in wide shots with optional motion crops and clearer thumbnails. <!-- refs: 7028b42 8eaacb9 -->
- **Search in Russian** for objects, dates and times, even offline. *With contributions from [@itsmepetrov](https://github.com/itsmepetrov)* <!-- refs: a4215b0 -->

**Credits**

Thank you to [@itsmepetrov](https://github.com/itsmepetrov) for contributing to this release.

### Features

- Choose hardware acceleration in Home Assistant without editing the configuration file. [`cec6243`](https://github.com/seeARMS/keystone/commit/cec6243d4b0d8d40453a99b389d98649ac577609)
- Enable motion crops to spot small animals that are easy to miss in a wide shot. [`7028b42`](https://github.com/seeARMS/keystone/commit/7028b42323f0b19dc1fcffe3312648c3a7437bf6)
- AI Port can time events from motion alarms on Nest cameras bridged through Scrypted. [`5a4f139`](https://github.com/seeARMS/keystone/commit/5a4f1391874903324102a838d49c379549833abd)
- Find Anything understands Russian searches, including dates and times, offline. [`a4215b0`](https://github.com/seeARMS/keystone/commit/a4215b0e9a4c125bc23f8f10845ed88901f8ce17)
- Search the [manual](https://keystone.armstr.ng/docs/) or ask a setup question with Ask AI. [`11dcbfd`](https://github.com/seeARMS/keystone/commit/11dcbfd20b8a09ca8180a397a7bed7fd244284dd)

### Fixes

- Intel hosts avoid a second copy of the model that could exhaust memory as Home Assistant started Keystone. [`d251bcd`](https://github.com/seeARMS/keystone/commit/d251bcda400fb0b25047a5dcb7507d87007812da)
- Failed models release their memory before Keystone tries a replacement, reducing spikes during recovery. [`7e9b7a6`](https://github.com/seeARMS/keystone/commit/7e9b7a686d40cfedb0ece9314b0c1689f195c50b)
- Busy AI Ports skip stale frames so detections stay near the action in live video. [`d83a321`](https://github.com/seeARMS/keystone/commit/d83a3213d82887998375ef3b5deff5aeb4e93b9c)
- AI Port detects unsupported Intel video scaling and falls back before a camera sits idle. [`f573400`](https://github.com/seeARMS/keystone/commit/f573400f0df2ee9ba2bfc5103486e077ab9cf5b1)
- Older Intel GPUs can keep converting H.265 video when the driver rejects the default encoding mode. [`2a9fa7c`](https://github.com/seeARMS/keystone/commit/2a9fa7c62c2a185632851a1ac18c438d3fa326ec)
- Small wildlife gets a clearer thumbnail and is less likely to appear twice in Protect. [`8eaacb9`](https://github.com/seeARMS/keystone/commit/8eaacb9874371f573471bcd55c02f956f482b9d0)
- Ask AI can still find a page while it indexes an update. [`05c2ef1`](https://github.com/seeARMS/keystone/commit/05c2ef199336d45f67c29850ca9ea14b5be6e91a)
- A timeout removing an old page no longer blocks other updates to Ask AI. [`45f1da6`](https://github.com/seeARMS/keystone/commit/45f1da63ce79ba1e5f02128741374290c1539efd)

### Maintenance

- The setup overview explains which cameras need an AI Key, an AI Port or both. [`6fb3e8d`](https://github.com/seeARMS/keystone/commit/6fb3e8dd57c6c7d772ef21f8d2816f6492afce8d)
- The camera guide explains when H.265 video needs conversion for Protect. [`e6e654d`](https://github.com/seeARMS/keystone/commit/e6e654d565385dee6b77358d1e36c7d1ddbc9980)
- Search covers instructions inside tabs, and older links still lead to the right guide. [`495979e`](https://github.com/seeARMS/keystone/commit/495979e95a1df7292134a2ce3511049c90bb7ee7)
- The manual groups related guides to help you find setup steps for your hardware. [`7d9cc4a`](https://github.com/seeARMS/keystone/commit/7d9cc4a65a73b7677052506a450460e15d681803)

## 0.1.12

2026-12-08 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.12)

Protect can trigger a face alarm while the visitor is still there <!-- refs: 8e990da -->

> **AI Port upgrade.** The old version closes AI Port streams during the update. If `FLV sink … disconnected` warnings repeat, wait up to two minutes for streams to recover before restarting Keystone.

> **Hosted transcription.** OpenAI shuts down `whisper-1` on February 26, 2027. Local Whisper is unaffected. Changing only the model to `gpt-transcribe` fails because Keystone still requests segment timestamps that the model doesn’t support. Set `stt.window_seconds: 5` to send speech in short windows and get approximate cue times. See the [speech setup guide](https://keystone.armstr.ng/docs/features/speech-and-audio/#stt-openai).

- **AI Port reconnects more reliably** after a restart by closing old streams and spacing out retries. <!-- refs: 01eb98e 82cbc25 -->
- **Use your camera’s own motion alarms** to mark when an AI Port event starts and stops. *With contributions from [@itsmepetrov](https://github.com/itsmepetrov)* <!-- refs: cb2b4db -->

**Credits**

Thank you to [@itsmepetrov](https://github.com/itsmepetrov) and [@shiwng](https://github.com/shiwng) for contributing to this release.

### Features

- AI Port can use your camera’s own motion alarms to mark when an event starts and stops. [`cb2b4db`](https://github.com/seeARMS/keystone/commit/cb2b4db39664df970abc13274cd2e76c43259199)
- Choose OpenAI to read plates in AI Key events when local recognition struggles. [`acb6517`](https://github.com/seeARMS/keystone/commit/acb6517b8227da042cc8b06bc4c988cc7ac0930a)
- You can transcribe recordings with GPT models that return text without timestamps. [`0091b24`](https://github.com/seeARMS/keystone/commit/0091b242267bcee4e3b816fddc5edb7d01aaa631)

### Fixes

- Protect receives face matches during the event so face alarms can fire while someone is still there. [`8e990da`](https://github.com/seeARMS/keystone/commit/8e990daf9f89a9dbc7d2592c430e9969077df8a8)
- AI Port closes its old video connections promptly so Protect accepts new ones after a restart. [`01eb98e`](https://github.com/seeARMS/keystone/commit/01eb98e48aba79f8bc18a1c830987c0d09d6344a)
- Repeated disconnects trigger longer pauses between retries so Protect has time to recover. [`82cbc25`](https://github.com/seeARMS/keystone/commit/82cbc2505db2085e35c139af24367ec513d675bd)
- Intel GPUs can convert H.265 streams without repeatedly interrupting live video. [`cbb8acf`](https://github.com/seeARMS/keystone/commit/cbb8acf39a572a9befacf50a191a954d9b345ccf)
- Keystone no longer treats a tentative description such as “maybe a Ford” as a confirmed vehicle make. [`bd83b96`](https://github.com/seeARMS/keystone/commit/bd83b9602f8a49ec9af2e08eeea0d318ed5153fe)

### Maintenance

- The project overview identifies the author and links to independent coverage of Keystone. [`6ebdb32`](https://github.com/seeARMS/keystone/commit/6ebdb322f4e32b20f77bed5a690a3884baf63698)

## 0.1.11

2026-12-08 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.11)

Search footage in Dutch, German or French *With contributions from [@Calimerorulez](https://github.com/Calimerorulez), [@LowBoBYT](https://github.com/LowBoBYT), and [@pducharme](https://github.com/pducharme)* <!-- refs: 4cdc344 390e3d9 1c6df0f -->

> **Upgrade.** ONVIF substream discovery opens a second camera connection. If video stutters or the camera allows only one connection, set `aiport.substream_discovery: false`.

- **Use less bandwidth** when viewing the Protect camera grid on Medium or Low. *With contributions from [@davidyang](https://github.com/davidyang)* <!-- refs: ff9a066 -->
- **Run captions on compatible Intel hardware** without a separate vision server. *With contributions from [@curtis8523](https://github.com/curtis8523)* <!-- refs: 76bb27b -->
- **Get a warning** if Keystone stops analyzing a camera or Protect stops saving search results. <!-- refs: b118cc7 42f685b -->

**Credits**

Thank you to [@Calimerorulez](https://github.com/Calimerorulez), [@curtis8523](https://github.com/curtis8523), [@davidyang](https://github.com/davidyang), [@jonathanq](https://github.com/jonathanq), [@LowBoBYT](https://github.com/LowBoBYT), and [@pducharme](https://github.com/pducharme) for contributing to this release.

### Features

- Protect’s Medium and Low views use a smaller camera stream so remote viewing needs less bandwidth. [`ff9a066`](https://github.com/seeARMS/keystone/commit/ff9a06606c493cc9aaae3f12b8fc7313f62fcf87)
- Run captions directly on compatible Intel hardware without setting up a separate vision server. [`76bb27b`](https://github.com/seeARMS/keystone/commit/76bb27b3dc0bcd127fd1e749649c2a6857d2bd72)
- Search footage in Dutch with everyday time phrases such as “gisteravond”. [`4cdc344`](https://github.com/seeARMS/keystone/commit/4cdc3448326cb6a44ffa4b927a1b75181ae39a7f)
- Find Anything understands German searches for objects and times of day. [`390e3d9`](https://github.com/seeARMS/keystone/commit/390e3d97a4ddcdae772583577ed82b7a97dc3bbd)
- Ask for footage in French using phrases such as “hier soir”. [`1c6df0f`](https://github.com/seeARMS/keystone/commit/1c6df0ff666d12e477a330778f2966c9237c112b)
- Older Intel GPUs can encode video for Protect while the CPU handles decoding. [`0c8120f`](https://github.com/seeARMS/keystone/commit/0c8120fc82f03aff994a7965f0d61afef57151bc)
- Home Assistant and all-in-one installs can allow a trusted address when Protect connects through a router. [`8398f98`](https://github.com/seeARMS/keystone/commit/8398f98554cc5efcb77a9b4563057c2f0f1e05ca)
- Startup warnings point to misspelled settings so you can correct them before troubleshooting the camera. [`d222dc0`](https://github.com/seeARMS/keystone/commit/d222dc04ec76c0f7483fa8a218de876bc996f2e2)
- The dashboard names paired cameras that have gone three minutes without analyzing a frame. [`b118cc7`](https://github.com/seeARMS/keystone/commit/b118cc732778d98f03d582bb3c3b293a5f366b92)
- Find Anything warns when Protect cannot reach the search database or stops saving results. [`42f685b`](https://github.com/seeARMS/keystone/commit/42f685b162d2aa4d16247f8ea64bde397f020e7b)

### Fixes

- When analysis falls behind, the detection marker stays with the recorded action. [`5053c97`](https://github.com/seeARMS/keystone/commit/5053c97f29a2ac77c8569eca888add7a08e6c17b)
- AI Port switches to software decoding if the Intel decoder runs but delivers no frames. [`ead3071`](https://github.com/seeARMS/keystone/commit/ead30715d9c11fd5fbf591d2a064576c67cbde41)
- Closing AI Port cancels pending video waits so a stalled camera cannot hold up shutdown. [`59422f2`](https://github.com/seeARMS/keystone/commit/59422f29a109044ba6af18d3d3c18bf0785a2b51)
- Captions are less likely to mistake a familiar vehicle’s name for a person. [`3c3406c`](https://github.com/seeARMS/keystone/commit/3c3406cf385521471a521164aafbf1b58f2b45a0)
- Search results include only vehicle makes the caption actually identifies. [`86d6e9c`](https://github.com/seeARMS/keystone/commit/86d6e9c70a9fdbf97b05811d6bd481cc46a7670a)
- A one-character reading error is less likely to trigger a fresh alert for a parked car. [`d1da1d9`](https://github.com/seeARMS/keystone/commit/d1da1d961cd72a8d75b3e787910902699efe85fd)
- Protect shows an empty queue when backfill is enabled but no work is pending. [`e2ef728`](https://github.com/seeARMS/keystone/commit/e2ef728a5e396c73782c1cd885a880acae5650c2)
- The Debian 13 installer adds the Intel runtime needed to keep models on the GPU. [`03fa6ab`](https://github.com/seeARMS/keystone/commit/03fa6ab96f5f74f570857b3622c68b46c8a57779)
- Setting a nested search option through the environment no longer prevents startup. [`201c4a3`](https://github.com/seeARMS/keystone/commit/201c4a3bc49142835a527d4b20fa2e9df52878bc)
- A closed connection to the vision server gets one retry so the event can still receive a caption. [`b41cb5d`](https://github.com/seeARMS/keystone/commit/b41cb5d921a844fa765a8e2eb548af2831506a01)

### Maintenance

- Controller certificate checks require TLS 1.2 or newer when you establish trust. [`07cb468`](https://github.com/seeARMS/keystone/commit/07cb4680efcb33c69226231c108f233868142456)
- The Home Assistant Green guide explains how to adopt Keystone across network boundaries. [`eafccae`](https://github.com/seeARMS/keystone/commit/eafccae9293f534203249c2e46c4f3a85293505d)
- The guide explains how to remove Keystone from Protect while keeping your recordings. [`02674c5`](https://github.com/seeARMS/keystone/commit/02674c5f29bd28f271219d1599344622d53be90c)

## 0.1.10

2026-12-07 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.10)

One camera connection for live video and analysis <!-- refs: 13085d5 -->

> **Upgrade.** In Home Assistant, enable **Backfill older events** again if you previously enabled it in `/data/config.yaml`. The new switch overrides that file and defaults to off. On macOS, run `keystone macos setup` once after updating to reduce database permissions. If you switch search models, reindex existing events to keep them searchable.

- **Choose which cameras and objects get captions**, such as people at the front door. <!-- refs: ab536d0 77d91e3 -->
- **Check plate readings** with confidence scores and corrections for your region. *With contributions from [@LowBoBYT](https://github.com/LowBoBYT)* <!-- refs: ec2509f 21e99f7 -->
- **Convert H.265 video for Protect** on a supported GPU. *With contributions from [@davidcoulson](https://github.com/davidcoulson)* <!-- refs: ea2a81e -->

**Credits**

Thank you to [@BrunoTCouto](https://github.com/BrunoTCouto), [@curtis8523](https://github.com/curtis8523), [@davidcoulson](https://github.com/davidcoulson), [@itsmepetrov](https://github.com/itsmepetrov), and [@LowBoBYT](https://github.com/LowBoBYT) for contributing to this release.

### Features

- Choose which objects trigger captions so you can describe people and skip passing cars. [`ab536d0`](https://github.com/seeARMS/keystone/commit/ab536d040b12b5fcf4951418bfe381fea8948dd9)
- Choose which cameras may send images to the vision provider for captions and summaries. [`77d91e3`](https://github.com/seeARMS/keystone/commit/77d91e33f01835bbe4f1919e277e59b6af248232)
- An optional second check filters out animal detections that are really part of a person or car. [`16e3b3e`](https://github.com/seeARMS/keystone/commit/16e3b3e5912b775ba985c62ced1f2b22d3e53abd)
- Choose the LAION search model to match footage indexed by a UNVR G2’s built-in AI controller. [`1d42f0c`](https://github.com/seeARMS/keystone/commit/1d42f0c1a236e9a0b1b6d9cd5b84c3e7283b606a)
- Supported GPUs can convert H.265 camera video to H.264 for Protect. [`ea2a81e`](https://github.com/seeARMS/keystone/commit/ea2a81ef67091704c1215e1b6a7a35015667d941)
- Use a custom address for an OpenAI-compatible vision service with a nonstandard path. [`27b9cd8`](https://github.com/seeARMS/keystone/commit/27b9cd878f207683838c64cbd4c886a46834481e)
- Turn on indexing for older recordings from the Home Assistant app. [`1349085`](https://github.com/seeARMS/keystone/commit/13490852d59064692b4cd3d5bc1c1ccad75bb525)
- Plate tiles in Protect show how confident Keystone is in each reading. [`ec2509f`](https://github.com/seeARMS/keystone/commit/ec2509f86bfb3295b8aec3fde4b5821df8c2eb1e)
- Keystone warns when Protect has plate recognition turned off for the AI Key. [`06585c0`](https://github.com/seeARMS/keystone/commit/06585c0a506659a0291f65625e36ace8443467ca)
- A startup warning tells you when your chosen video decoder is unavailable. [`7b8b5b2`](https://github.com/seeARMS/keystone/commit/7b8b5b250dbcb9e2cd742b4b7afd26d760d38da4)

### Fixes

- Sharing one stream prevents cameras with connection limits from dropping video when analysis starts. [`13085d5`](https://github.com/seeARMS/keystone/commit/13085d5e9d7c0932cd48736386ea758aa9daf7f5)
- NVIDIA and AMD models retry the GPU after a temporary failure so they don’t stay on the CPU until restart. [`8813ca4`](https://github.com/seeARMS/keystone/commit/8813ca4eb8edbb83514b2e49d61b02e46e112412)
- AI Port-only installs skip the unused database, freeing space on smaller hosts. [`ededb34`](https://github.com/seeARMS/keystone/commit/ededb34507f0e366acf4d2f7da91ac0012620c4b)
- Captions use the camera names from Protect so you can identify the source of an event. [`6f0894e`](https://github.com/seeARMS/keystone/commit/6f0894e33314017d5a57c0d1d8bcf4005bac9aea)
- Captions keep the person walking a dog even when Protect flags only the animal. [`a5f27f1`](https://github.com/seeARMS/keystone/commit/a5f27f1975d1df5604b169c3db4a85a81600c2ab)
- A stalled Protect connection times out so AI Port can try again. [`84641a1`](https://github.com/seeARMS/keystone/commit/84641a16ae2b455719550538ce46ded214ce2f3d)
- Proxmox can find the requested release even when the host has no Git installation. [`e2f3ef8`](https://github.com/seeARMS/keystone/commit/e2f3ef8e67487d48633b3aaa20106ab9f70bfe86)
- Native upgrades keep NVIDIA acceleration working by preserving the CUDA runtime. [`bb8cba7`](https://github.com/seeARMS/keystone/commit/bb8cba727a2d90483461e8541aa5876dc352fa54)
- The all-in-one image shows why an external database refused its connection. [`afa992a`](https://github.com/seeARMS/keystone/commit/afa992afe4abea8e073f93315114ffa3e981cd62)
- Hosts without an Intel accelerator use a lighter CPU fallback to save memory. [`edac05b`](https://github.com/seeARMS/keystone/commit/edac05bb7ba24e70ee93c631423ca99a2522279b)
- Startup errors identify the Protect address and port to check when the certificate request fails. [`5615a43`](https://github.com/seeARMS/keystone/commit/5615a43aa075ecba3a358f7f90460463566755ba)
- AI Port filters out extra camera data that can interfere with H.264 playback in Protect. [`34e0b47`](https://github.com/seeARMS/keystone/commit/34e0b47655592afbdb83bed1614a0d1f1cc41708)
- Repeated sightings of a parked car no longer upload its plate on every event. [`6628195`](https://github.com/seeARMS/keystone/commit/662819553429d341f317b7d9456bdb2104c0214d)
- Plate corrections follow the selected region so valid letters and digits survive recognition. [`21e99f7`](https://github.com/seeARMS/keystone/commit/21e99f7b401c84be700475077a2406a0113af5ad)
- The all-in-one image repairs file ownership so running a command as root won’t disable face recognition. [`e369ba3`](https://github.com/seeARMS/keystone/commit/e369ba305825fb0ec3dcfea9f6ea812e271be455)
- Unraid starts even when a saved template leaves a provider field blank. [`a3379d1`](https://github.com/seeARMS/keystone/commit/a3379d129b9825b9158cbeb0298d967766a0eb03)

### Maintenance

- Keystone’s database account no longer needs permission to create other accounts. [`3100f4b`](https://github.com/seeARMS/keystone/commit/3100f4b96a7a0c0f1be950e016737438271f2145)
- The Home Assistant guide shows how to free port 443 for AI Port while keeping remote access. [`d1b1a39`](https://github.com/seeARMS/keystone/commit/d1b1a397cc7013aaef7762b96883a68bb5133ad6)
- The pairing guide lists Protect’s 3840 × 2160 limit so you can check a camera before connecting it. [`e9c25fc`](https://github.com/seeARMS/keystone/commit/e9c25fced6de5b7a2640f5e4ca54e69f90f76e24)
- Citation details make it easier to credit Keystone in research or documentation. [`d99702e`](https://github.com/seeARMS/keystone/commit/d99702e5309e9d49ac073ad5f5212863969d3148)
- The dashboard and setup guides link directly to the project’s support page. [`8b445d0`](https://github.com/seeARMS/keystone/commit/8b445d0852fb008af76ae5f9092f8a1351b43b47)

## 0.1.9

2026-12-05 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.9)

AI Summaries take priority over background captions <!-- refs: da98dc0 -->

- **Fewer false alerts** when the camera switches to night vision or adjusts exposure. <!-- refs: 0c3f25a -->
- **Find objects anywhere in an event**, even if they appeared outside the part used for the caption. <!-- refs: e22f87d -->
- **Free up CPU time** by running object detection and part of speech recognition on NVIDIA graphics. *With contributions from [@BrunoTCouto](https://github.com/BrunoTCouto) and [@micahfocht](https://github.com/micahfocht)* <!-- refs: 5d11201 d8a687a 1e763e5 -->

**Credits**

Thank you to [@BrunoTCouto](https://github.com/BrunoTCouto), [@itsmepetrov](https://github.com/itsmepetrov), [@micahfocht](https://github.com/micahfocht), [@rknightion](https://github.com/rknightion), [@RobertDWhite](https://github.com/RobertDWhite), and [@rwinikates](https://github.com/rwinikates) for contributing to this release.

### Features

- AI Port can use encrypted video streams from paired UniFi cameras. [`2385ce6`](https://github.com/seeARMS/keystone/commit/2385ce6f21d5a1584f29e3260e886ab2b4374138)
- AI Port can run object detection on an NVIDIA GPU to free up CPU time. [`5d11201`](https://github.com/seeARMS/keystone/commit/5d11201ee81dfe27cf10f1ec5833922f286a49b2)
- Whisper can offload part of speech recognition to an NVIDIA GPU. [`d8a687a`](https://github.com/seeARMS/keystone/commit/d8a687aadcca646118b194ba61e5e7ba4c2f8e5c)
- Prebuilt CUDA images let you use NVIDIA acceleration on amd64 without building Keystone yourself. [`1e763e5`](https://github.com/seeARMS/keystone/commit/1e763e521a22752534bff1582f58440b955ae402)
- You can send images first or require structured replies to suit your vision server. [`034a222`](https://github.com/seeARMS/keystone/commit/034a22237d71bf42349432f41552abb2753a3e8b)
- Choose a lighter memory profile to run the Home Assistant app on a smaller host. [`c5180d4`](https://github.com/seeARMS/keystone/commit/c5180d462bdd95486666f83e6321dc6caad0f095)
- Choose YuNet and SFace for face recognition on hardware with less processing power. [`09a2f38`](https://github.com/seeARMS/keystone/commit/09a2f38b48e147aafa7ac1c1d831926987ae7f18)
- Track Keystone’s workload and health in Prometheus through `/metrics`. [`1c0b868`](https://github.com/seeARMS/keystone/commit/1c0b86871b2c645836eaf0e5a768ef31010169c1)

### Fixes

- AI Summaries can pause a background caption so you get an answer before Protect times out. [`da98dc0`](https://github.com/seeARMS/keystone/commit/da98dc0f412058002c14d7fc05ed848a6fb3cb00)
- Switching to night vision or adjusting exposure is less likely to trigger a false detection. [`0c3f25a`](https://github.com/seeARMS/keystone/commit/0c3f25ad68d434509dd63c8bae124dad271dcf48)
- Cameras with connection limits can deliver full-size snapshots without opening another stream. [`7a5db8c`](https://github.com/seeARMS/keystone/commit/7a5db8c36b7c4be73d3a8e80775a9976454abaa8)
- Protect displays CPU and memory usage at the correct scale. [`dc74573`](https://github.com/seeARMS/keystone/commit/dc74573068fce467f57274bd957de97da5f1290c)
- Find Anything indexes objects throughout the event, including those outside the caption window. [`e22f87d`](https://github.com/seeARMS/keystone/commit/e22f87dc61c4946aa28acf10eb5554b2d6031fa4)
- Limiting video processing threads keeps memory use down when many cameras run together. [`a04cce0`](https://github.com/seeARMS/keystone/commit/a04cce05a2764b26c6fd58aae7a7800d060e144e)
- The all-in-one image prepares its data folder before checking an external database so startup can finish. [`c557e52`](https://github.com/seeARMS/keystone/commit/c557e5206e9b4c2409c6e0593f847801e0e7c7d0)
- Keystone retries invalid Intel GPU results on the CPU so recordings remain searchable. [`1d17a54`](https://github.com/seeARMS/keystone/commit/1d17a542ec8e9715f70ce2242eccbe40b5748a3b)
- The Proxmox installer uses the scripts for your chosen release to avoid mixing incompatible versions. [`1616a09`](https://github.com/seeARMS/keystone/commit/1616a091050a6f5e068bed5de439f9c2916c78ca)
- Detections line up with the recording again after a camera reboots. [`a11a374`](https://github.com/seeARMS/keystone/commit/a11a374ae483458c615b6184c4cbebd012291715)
- Tracking boxes follow moving subjects more smoothly in Protect. [`99dc6b4`](https://github.com/seeARMS/keystone/commit/99dc6b4ebb56b31d3ada2902c72999e9f194cc8f)
- Captions are less likely to describe something seen earlier on a different camera. [`276203e`](https://github.com/seeARMS/keystone/commit/276203ee2b3823dae4de985635c342bca6f9bfc7)
- Find Anything can answer a first search while it builds the index in the background. [`36fda3d`](https://github.com/seeARMS/keystone/commit/36fda3d1e9c8ee72f196642ec62b7552c3a14e87)

### Maintenance

- The issue form directs setup questions to Discussions so you can find answers from other users. [`a0aad1f`](https://github.com/seeARMS/keystone/commit/a0aad1ff56e47bee4cf75f7b2840a4c7c59b8d9d)
- Home Assistant now shows the same version number as the Keystone release it runs. [`23f7c2c`](https://github.com/seeARMS/keystone/commit/23f7c2c750cdb2fa5ae23fb7586a58321320f53d)
- Releases use one version number to keep installer instructions and published builds in sync. [`e47a212`](https://github.com/seeARMS/keystone/commit/e47a212db32a5d289f08e9cffdd9d39ccb141942)
- A port conflict message explains why another app must free port 8080 for the AI Key. [`0d0a604`](https://github.com/seeARMS/keystone/commit/0d0a604d860184ab90cbc99f95886a3ac44f06a4)
- CUDA builds leave more cache space for the other Docker images to speed up rebuilds. [`83e3f6e`](https://github.com/seeARMS/keystone/commit/83e3f6e87f5fabeb5a782d4ccf10d313c6a7eecc)

## 0.1.8

2026-12-05 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.8)

One walk past the camera is less likely to split into several events <!-- refs: e3df7a1 -->

- **Choose your language** for event descriptions and AI Summaries with `vision.language`. *With contributions from [@itsmepetrov](https://github.com/itsmepetrov)* <!-- refs: e1f0fc4 4c78fb3 -->
- **Review clearer thumbnails** and captions that include the start of the event. *With contributions from [@dnwk](https://github.com/dnwk)* <!-- refs: 7830e84 c5bb86c -->

**Credits**

Thank you to [@bluzername](https://github.com/bluzername), [@dmkjr](https://github.com/dmkjr), [@dnwk](https://github.com/dnwk), and [@itsmepetrov](https://github.com/itsmepetrov) for contributing to this release.

### Features

- The Home Assistant app can use an Intel GPU on supported amd64 hosts. [`bcf09fd`](https://github.com/seeARMS/keystone/commit/bcf09fd57853c1a022dfc1608a44714ef9a1b4fb)
- Set `vision.language` to read event descriptions and AI Summaries in your preferred language. [`e1f0fc4`](https://github.com/seeARMS/keystone/commit/e1f0fc4545c8969987815ee29caa0815dc40ad33)
- The all-in-one image can reuse an existing PostgreSQL server for search. [`757eef6`](https://github.com/seeARMS/keystone/commit/757eef68bf84ca48830b477c40f031ed7eb6491d)
- Check when Protect last reported its Face Recognition setting directly on the dashboard. [`0ea0a09`](https://github.com/seeARMS/keystone/commit/0ea0a097b645a41af03f4a2f1756464c72d62875)

### Fixes

- AI Port follows a moving subject as one event even at one or two frames per second. [`e3df7a1`](https://github.com/seeARMS/keystone/commit/e3df7a14914ee50ec6bec2a1a10bf1b64c2799aa)
- Square thumbnails from the full camera image keep detections sharp and correctly proportioned. [`7830e84`](https://github.com/seeARMS/keystone/commit/7830e847b9f3df473c9f94c3dcf28207344c5180)
- Captions describe the event more accurately by sampling from the recording’s actual start. [`c5bb86c`](https://github.com/seeARMS/keystone/commit/c5bb86c42dd999a029a5e7a2e680b034b211a001)
- Native installs let trusted controller addresses reach the database when a router changes the source address. [`9a4da8e`](https://github.com/seeARMS/keystone/commit/9a4da8e4761b5ee7ffef2da7f917e42433514c97)
- A model repeating its example response no longer leaves a placeholder word in your captions. [`ef7416e`](https://github.com/seeARMS/keystone/commit/ef7416e462187c73e40292c8a00e961c96eded00)
- Event captions stick to your chosen language more consistently. [`4c78fb3`](https://github.com/seeARMS/keystone/commit/4c78fb332414f88d18193af4337b17166fc45d1a)

## 0.1.7

2026-12-04 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.7)

Fewer night alerts for objects that stay put <!-- refs: 0e1d4f3 -->

- **Older Intel systems can start on the CPU** if the graphics driver crashes during startup. <!-- refs: 6b08620 948d3c4 -->
- **Fewer false speech alerts** when the camera picks up birdsong. <!-- refs: 8d816cb -->

**Credits**

Thank you to [@micahfocht](https://github.com/micahfocht) for contributing to this release.

### Features

- Standard Docker images can use AMD graphics to decode camera video. [`5ff255c`](https://github.com/seeARMS/keystone/commit/5ff255cff3b5c750a3459ee0d79b4d50004cb85d)
- The Intel images include drivers for older GPUs so more hosts can accelerate recognition. [`6b08620`](https://github.com/seeARMS/keystone/commit/6b08620bac3b617fdddd7c55b5e2e3e9ddd8f466)

### Fixes

- If an older Intel driver crashes during startup checks, Keystone can still start on the CPU. [`948d3c4`](https://github.com/seeARMS/keystone/commit/948d3c4fe58196e030f6ea91bd7bd473c218ac1f)
- AI Port learns the background of a scene so stationary objects trigger fewer night alerts. [`0e1d4f3`](https://github.com/seeARMS/keystone/commit/0e1d4f363184648e95feb1d1ac497a56b4fc2f15)
- Detection times reflect when the camera captured the action, even on slower hardware. [`27cbee2`](https://github.com/seeARMS/keystone/commit/27cbee268e892367380000a85593ec0d5a52af50)
- AI Port double-checks sounds such as birdsong before sending a speech alert. [`8d816cb`](https://github.com/seeARMS/keystone/commit/8d816cb9da009764eb850f3af284d4d9a474cb6b)
- The macOS installer stops leftover database processes so PostgreSQL starts cleanly in the background. [`8f7dfb4`](https://github.com/seeARMS/keystone/commit/8f7dfb453b65c777c177ed4478873e7c18a7fb3d)

### Maintenance

- Homebrew users receive the same formula that passed installation tests. [`235de72`](https://github.com/seeARMS/keystone/commit/235de72e2e82a466f18b693be78d5dca46e2d300)
- The contribution guide explains how to submit changes and report security concerns privately. [`dab11d2`](https://github.com/seeARMS/keystone/commit/dab11d2a37fa860b0bb6894fcd8a7f6451c54d0d)
- The Unraid guide shows how to install Keystone from Community Apps. [`b870cb9`](https://github.com/seeARMS/keystone/commit/b870cb98bbef61968b75adfc9bdc8fa4a502fcb5)
- The installation guide directs older Intel systems to the stable `:latest-intel` image. [`05c5de7`](https://github.com/seeARMS/keystone/commit/05c5de70e377ec29c6b3874b0ec3a1b478966fbf)

## 0.1.6

2026-12-04 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.6)

Open Keystone inside Home Assistant <!-- refs: d00c769 -->

- **Check which models use your GPU** and see when one falls back to the CPU. *With contributions from [@Doridian](https://github.com/Doridian)* <!-- refs: 1f47b1a 937d73e 2d5640b -->
- **Adopt an AI Key or AI Port again** after removing it from Protect. *With contributions from [@lilianmoraru](https://github.com/lilianmoraru)* <!-- refs: cd5dae8 -->

**Credits**

Thank you to [@Doridian](https://github.com/Doridian), [@lilianmoraru](https://github.com/lilianmoraru), and [@rwinikates](https://github.com/rwinikates) for contributing to this release.

### Features

- Open the dashboard from the Home Assistant sidebar without exposing a separate web port. [`d00c769`](https://github.com/seeARMS/keystone/commit/d00c7694146e4d0438907f44c61f564801679831)
- Supported AMD GPUs can run recognition models through MIGraphX. [`937d73e`](https://github.com/seeARMS/keystone/commit/937d73ebe98bdd808a986c7c31daa436fb2d6d24)
- The dashboard shows whether Protect’s Basic Understanding setting is enabled. [`6ce9951`](https://github.com/seeARMS/keystone/commit/6ce9951ad2221d695b5e21c7e6a2b9035b2e6e65)
- Standalone AI Ports can run alongside another instance and show the camera names you know from Protect. [`48d1168`](https://github.com/seeARMS/keystone/commit/48d1168b07867032c4ba684c56f02d048ec8a9ea)
- Startup checks tell you when a model falls back to the CPU. [`1f47b1a`](https://github.com/seeARMS/keystone/commit/1f47b1a1145c0e0b45c955436fa93fc2f7614cc4)
- Intel GPU images let Docker and Unraid users enable acceleration without building an image. [`2d5640b`](https://github.com/seeARMS/keystone/commit/2d5640b7a7f0f3163006debd2d929858654cd464)
- Linux installers can set up Intel acceleration, and one switch turns it off for troubleshooting. [`4fc5fd9`](https://github.com/seeARMS/keystone/commit/4fc5fd9e3b2225f96dbada98c4555d361f2b1a13)

### Fixes

- You can adopt an AI Key or AI Port again after removing it from Protect. [`cd5dae8`](https://github.com/seeARMS/keystone/commit/cd5dae8f1131a19bd40581658b80b0dfb5aab312)
- Queued captions can finish even after Protect stops waiting for the initial answer. [`febe48e`](https://github.com/seeARMS/keystone/commit/febe48e66c861ba5ee16544e85751252967dcfe9)
- Brief shapes in night vision are less likely to trigger person alerts. [`8d9e39a`](https://github.com/seeARMS/keystone/commit/8d9e39a911d80a46ee55c1a2f8def4cb1e4c9843)
- On-demand captions can use your configured API key and leave enough room for a reasoning model’s answer. [`9547665`](https://github.com/seeARMS/keystone/commit/9547665858a90079906048ffbecb656f77c7021b)

### Maintenance

- Home Assistant builds pull the latest released image so new installs get the current stable version. [`04eaa8e`](https://github.com/seeARMS/keystone/commit/04eaa8e11a9d52c72165aecfe3726afc0e8e6afc)

## 0.1.5

2026-12-04 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.5)

Protect can find Keystone across separate networks <!-- refs: 679c2e8 b0ba5a8 -->

- **Install Keystone as a Home Assistant app** and manage it from the app’s settings. <!-- refs: dcddc8e -->
- **Run AI Port on its own** if you don’t need an AI Key. <!-- refs: e226217 -->
- **Install on a NAS without a monitor**, including systems running TrueNAS SCALE. <!-- refs: 04dc59c -->

**Credits**

Thank you to [@dnwk](https://github.com/dnwk) and [@YellowSnowman23](https://github.com/YellowSnowman23) for contributing to this release.

### Features

- Install Keystone directly in Home Assistant OS and manage features through the app’s settings. [`dcddc8e`](https://github.com/seeARMS/keystone/commit/dcddc8e871fb3f366067c5d1e79abe4cc2bba965)
- Run just the AI Port on its own IP address when you don’t need an AI Key. [`e226217`](https://github.com/seeARMS/keystone/commit/e226217738746923b70f928261435d527402bad7)
- An optional CUDA setting lets NVIDIA GPUs run local recognition models. [`af8274e`](https://github.com/seeARMS/keystone/commit/af8274e5e834f2841b89bb634879628fdbaeac13)
- Apple Silicon can index footage faster for Find Anything. [`4f03d1b`](https://github.com/seeARMS/keystone/commit/4f03d1b1ed415e7946d0295db8dc628ea4b7326e)
- You can allow a trusted address when a router hides the Protect console’s original IP. [`07f7ba2`](https://github.com/seeARMS/keystone/commit/07f7ba233fe70e1f9f5dd4dc0eb3508d5d861a37)
- The setup wizard supports headless NAS installations, including TrueNAS SCALE. [`04dc59c`](https://github.com/seeARMS/keystone/commit/04dc59c17d1a1958729c59dbc1ecd854ffd71e71)
- Reset adoption from the command line to pair Keystone again after a certificate goes stale. [`ba52d4b`](https://github.com/seeARMS/keystone/commit/ba52d4bcf95664147176447db8b57540105bd958)

### Fixes

- Protect 7.4 can discover the correct device address even across VLANs with a direct announcement. [`679c2e8`](https://github.com/seeARMS/keystone/commit/679c2e811a8def26cc573af813f61c525c2526b2)
- AI Port can recover when camera audio fails and tells you when video must use H.264. [`3165f3a`](https://github.com/seeARMS/keystone/commit/3165f3ae9b687cddc5c593f1073ab7c0d036f684)
- Keystone retries an empty reply when an OpenAI-compatible model spends its answer budget on reasoning. [`006b26b`](https://github.com/seeARMS/keystone/commit/006b26b3f9f38473f4dbb8e5c6ea08e2d81dea4f)
- All vision providers now detect cut-off replies so incomplete descriptions are easier to spot. [`e05f352`](https://github.com/seeARMS/keystone/commit/e05f3521c24f980ee1e3eea268415afd0dd68dcf)
- Mac diagnostics flag missing discovery replies so you can tell where adoption stalled. [`b2446dc`](https://github.com/seeARMS/keystone/commit/b2446dc9a7c65b3e5a9f1fb30c7b2f83f1582187)

### Maintenance

- The adoption message explains how to find the right discovery port on another VLAN. [`b0ba5a8`](https://github.com/seeARMS/keystone/commit/b0ba5a80f95cd70105276684caeb7aa5339e811a)
- The project page gives users a direct way to sponsor Keystone. [`cbbf9d8`](https://github.com/seeARMS/keystone/commit/cbbf9d80a92169da70b9b1c1e082befcc14b0000)
- README badges show the current release, build status and license at a glance. [`d7b70ed`](https://github.com/seeARMS/keystone/commit/d7b70ed45af6d09f8be6ae8316e65db4fda66d6d)
- Installation tests get FFmpeg in a single download so package mirrors are less likely to delay checks. [`bccbdc7`](https://github.com/seeARMS/keystone/commit/bccbdc79e84248f57b47d473647780ad4b7c2c8a)
- Native Arm builds reduce the wait for Docker images on release day. [`3a70296`](https://github.com/seeARMS/keystone/commit/3a70296cab2b657dbf665f1fb8aa1f917cad87a1)
- The macOS face enhancement test gives more consistent results across machines. [`19257da`](https://github.com/seeARMS/keystone/commit/19257daefa758b7e9f6e64741b16c364deef7eb5)

## 0.1.4

2026-12-03 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.4)

Run Keystone on a Mac without Docker <!-- refs: 7d71fe3 -->

- **Free up CPU time** on Apple Silicon by accelerating recognition and video decoding. <!-- refs: 359dff7 -->

### Features

- Install Keystone with Homebrew and keep it running as a background service on macOS. [`7d71fe3`](https://github.com/seeARMS/keystone/commit/7d71fe3405627e7c2b621ecbd20a87504ea0fb52)
- Apple Silicon can accelerate recognition and video decoding to leave more CPU time for other tasks. [`359dff7`](https://github.com/seeARMS/keystone/commit/359dff7aa0ba2072a91f228e41d6d989a25c374a)

### Maintenance

- The Mac guide covers service restarts and how much memory to allow for local captions. [`af2e192`](https://github.com/seeARMS/keystone/commit/af2e19249c855028eb66c904710f176b532d9bf2)

## 0.1.3

2026-12-03 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.3)

Guided setup shows what’s enabled and what to do next <!-- refs: e880778 a84e75c -->

- **Protect finds Keystone more reliably** on hosts with several network connections. <!-- refs: f886e1b -->

### Features

- Installers walk you through optional features and confirm which ones are ready to use. [`e880778`](https://github.com/seeARMS/keystone/commit/e8807784b35c919a882acfddb8337ab4a5e2a7a2)

### Fixes

- Protect can find Keystone more reliably on hosts with several network interfaces. [`f886e1b`](https://github.com/seeARMS/keystone/commit/f886e1b2174c53a1c7dc3eb643e06d2de6d0e729)
- Protect 7.3.74 accepts enhanced face images again. [`42dda26`](https://github.com/seeARMS/keystone/commit/42dda26321ae7fc4ca2d60e3855d9e05378b9169)

### Maintenance

- The setup guide separates features that work by default from ones you need to enable. [`a84e75c`](https://github.com/seeARMS/keystone/commit/a84e75cdd25c3fc5acd7de07f4147d26e401f6a7)

## 0.1.2

2026-12-03 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.2)

Start with search and smart detections before choosing a vision server <!-- refs: 5fc981f 693a406 -->

- **Add smart detections** to UniFi cameras that lack them by pairing them with AI Port. *With contributions from [@Doridian](https://github.com/Doridian)* <!-- refs: fa1f455 -->
- **Docker Compose installs** need only two downloaded files. <!-- refs: 9b51bf1 -->

**Credits**

Thank you to [@Doridian](https://github.com/Doridian) for contributing to this release.

### Features

- Docker Compose installs need just two downloaded files to get started. [`9b51bf1`](https://github.com/seeARMS/keystone/commit/9b51bf1a57aca2b77508d4e138530936cd25603c)
- Unraid users can choose a vision provider or leave descriptions off in the all-in-one image. [`5fc981f`](https://github.com/seeARMS/keystone/commit/5fc981fbef1edbc74977d0beba0fcb6ae27353fd)
- Pair UniFi cameras that lack built-in smart detections with the virtual AI Port. [`fa1f455`](https://github.com/seeARMS/keystone/commit/fa1f455ffbf00c9046c90f447a10b917f9260b20)
- You can pass server-specific options to more OpenAI-compatible vision models. [`e7f7500`](https://github.com/seeARMS/keystone/commit/e7f75005154f0deec142650c3b922065e20729bc)

### Fixes

- Installers turn off descriptions when you skip the vision server so Keystone won’t keep trying to contact it. [`693a406`](https://github.com/seeARMS/keystone/commit/693a40662468cb076d2d811cf0c0d65944bd7f08)
- The AI Key waits for adoption before connecting so setup logs stay free of premature connection errors. [`0dfe5c9`](https://github.com/seeARMS/keystone/commit/0dfe5c99ff0fbd61c79d85aa2e2860cf274e7dc5)

### Maintenance

- The README puts the demo, installation steps and common questions within easy reach. [`b4670f6`](https://github.com/seeARMS/keystone/commit/b4670f6b9ccd9a042fbf9a49fa6021aaf74a419b)
- The camera overview makes it clear that Keystone also works with UniFi cameras. [`62a7917`](https://github.com/seeARMS/keystone/commit/62a79177a44ef7d45dc188ac8c6a330cd2564514)
- The guide explains hardware sizing and when a separate IP address helps with setup. [`65ca04c`](https://github.com/seeARMS/keystone/commit/65ca04c138d6b38b11c22228874af74dd6776718)

## 0.1.1

2026-12-03 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.1)

Unraid and Proxmox installs set up the database for you <!-- refs: 9a741ea f7cf559 -->

### Features

- The Unraid template runs Keystone and its search database in one container. [`9a741ea`](https://github.com/seeARMS/keystone/commit/9a741ea88a5c9d4adb12ec12b6849f0690ccddb1)
- A single command on your Proxmox host creates a Debian container and installs Keystone inside it. [`f7cf559`](https://github.com/seeARMS/keystone/commit/f7cf55909f5b16702d2ce04fa452744313d48feb)

## 0.1.0

2026-12-03 · [GitHub release](https://github.com/seeARMS/keystone/releases/tag/v0.1.0)

Run AI search and smart detections for Protect on your own hardware <!-- refs: f9eb44b -->

- **Find yesterday’s deliveries** by describing what you want and when it happened. <!-- refs: 3dd15c7 7d35021 a9a7699 1bb3be7 -->
- **Recognize familiar visitors and vehicles** with a local face gallery and names for license plates. <!-- refs: 1435c51 c045a6b 7240cf9 df86843 -->
- **Get alerts** for line crossings, packages and sounds such as breaking glass. <!-- refs: c6d839b e127b34 e55c106 f1c6438 -->
- **Read conversations in Protect** alongside the matching moment in a recording. <!-- refs: 71f8e30 80be370 -->

### Features

- A virtual AI Key and AI Port bring local analysis to Protect and paired third-party cameras. [`f9eb44b`](https://github.com/seeARMS/keystone/commit/f9eb44b12354397f6c872e4895430db72290aaa4)
- Describe each camera’s layout so captions can distinguish places such as your driveway and the street. [`3b36be7`](https://github.com/seeARMS/keystone/commit/3b36be7544afb6226afc1f963367ff1a15a9bb60)
- A local face gallery lets captions name people you recognize. [`1435c51`](https://github.com/seeARMS/keystone/commit/1435c51c13848f3aa242f0fc04b42e18fa4d4cff)
- Smaller models and narrower video frames let Keystone run on hosts with less memory. [`d0b2db5`](https://github.com/seeARMS/keystone/commit/d0b2db528f0f0ecef1ed7fe14686333fec28e473)
- Assign names to familiar license plates so captions can identify your vehicles. [`c045a6b`](https://github.com/seeARMS/keystone/commit/c045a6b27bbf03ca9d2c43abe3ebd9579633a2a8)
- Draw lines and loitering zones to catch crossings or people lingering near an entrance. [`c6d839b`](https://github.com/seeARMS/keystone/commit/c6d839b60981fcbaf53e65c935163dd38f3354e1)
- Index older Protect events so you can search footage recorded before installing Keystone. [`3dd15c7`](https://github.com/seeARMS/keystone/commit/3dd15c72bdd1fc8a607fe38ec8eebff20e850cf1)
- Enhance a face image in Protect to see more detail. [`973457b`](https://github.com/seeARMS/keystone/commit/973457b954a2384219b1cf2b9737fbebcaa6dbe0)
- Read recorded conversations in Protect with speech-to-text. [`71f8e30`](https://github.com/seeARMS/keystone/commit/71f8e30de47c58c04e9dc1d5007c533b99082127)
- Protect offers crossing counts and exclusion zones for paired AI Port cameras. [`e127b34`](https://github.com/seeARMS/keystone/commit/e127b3493a903880eaf8737a299fa89af4421ed0)
- AI Port can alert you when a camera picks up speech. [`9731e8d`](https://github.com/seeARMS/keystone/commit/9731e8df4fac9562f1dc0da28483a80f052418d5)
- One camera feed can supply several Protect video channels at once. [`5e5e150`](https://github.com/seeARMS/keystone/commit/5e5e1505fd0b61e40e144c552bdc5fa3ad106d53)
- Face matches from the AI Key and AI Port appear in Protect’s own recognition tools. [`7240cf9`](https://github.com/seeARMS/keystone/commit/7240cf94b037a71201770db0ee58dbf7600220b3)
- Search for license plates read from both UniFi and paired third-party cameras. [`df86843`](https://github.com/seeARMS/keystone/commit/df8684371ba35f66d2c19c8ed376fec81971fed0)
- Protect can receive a face and a plate from the same event without losing either result. [`530f4be`](https://github.com/seeARMS/keystone/commit/530f4beebc46fc1f9594495d7766108d6616ebb5)
- Intel hardware can handle video decoding and recognition to reduce CPU load. [`8ae56ba`](https://github.com/seeARMS/keystone/commit/8ae56ba81183236265475cd5b1575df3fc482ace)
- Smart Audio can flag nine kinds of sounds, including alarms and breaking glass. [`f1c6438`](https://github.com/seeARMS/keystone/commit/f1c64383477f2aaae083e0363c13e4b8f30ceab6)
- AI Port recognizes packages so you can check when a delivery arrived. [`e55c106`](https://github.com/seeARMS/keystone/commit/e55c106d5e805d382d3045bff7c78b754104a119)
- A local status page shows live activity and service diagnostics for troubleshooting. [`fa8849f`](https://github.com/seeARMS/keystone/commit/fa8849f1e757194a96daec684c7e198c85fdb3ff)
- The activity feed shows package and sound detections alongside camera events. [`a19787a`](https://github.com/seeARMS/keystone/commit/a19787a779e73dacb1261fb1960d3862654d47be)
- Choose a Whisper model for your GPU and filter outdoor noise for clearer transcripts. [`b589d50`](https://github.com/seeARMS/keystone/commit/b589d502ccca437c7ec02478f9b637ac97c410a0)
- Combining several reads of a small plate helps recover characters that are hard to see. [`48b4116`](https://github.com/seeARMS/keystone/commit/48b4116ece946963af29fd66bf034b9412e99c97)
- Narrow a visual search to a time window such as yesterday evening. [`7d35021`](https://github.com/seeARMS/keystone/commit/7d3502155a5c5747e3d26593d80005b4941806dc)
- Person scans can use the AI Port detector to separate people in the same frame. [`c6d2b12`](https://github.com/seeARMS/keystone/commit/c6d2b121d47eea342d5e180162fe9e7109bcf2c8)
- The redesigned dashboard puts matched names on events so you can spot familiar visitors quickly. [`64f85e8`](https://github.com/seeARMS/keystone/commit/64f85e8dfceb3ad57dd4631eb2530ee0fd4d29e6)
- Explore the dashboard with sample events before connecting any cameras. [`09fa302`](https://github.com/seeARMS/keystone/commit/09fa302c608ca389a63f1218013ee973979c6ede)
- Captions can follow a person and their companions as they move between cameras. [`30921ad`](https://github.com/seeARMS/keystone/commit/30921ad92e7233b4d1dabd9470046635d1f3131d)
- Find Anything can match the meaning of a description even when it differs from the saved tags. [`a9a7699`](https://github.com/seeARMS/keystone/commit/a9a769930d7e8b3f58bef681ed0cdf70b8429e41)
- Recent activity and camera events stay on the dashboard after a restart. [`52cc11e`](https://github.com/seeARMS/keystone/commit/52cc11ed881d6f3831a77de1833d8b50630b481b)
- Prebuilt Docker images let you install on Intel, AMD or Arm hosts without compiling Keystone. [`b970031`](https://github.com/seeARMS/keystone/commit/b9700314aba37d188e178c63391e1ae32cbb6d4b)
- A setup script installs Keystone in a Proxmox container or on Debian or Ubuntu. [`98129f7`](https://github.com/seeARMS/keystone/commit/98129f7b563da4c47d9851e0b7c3ebdeba3d3732)

### Fixes

- A delivery search can find the courier and van even when no package is visible. [`c1ebf3c`](https://github.com/seeARMS/keystone/commit/c1ebf3cf1365445fa0ee2becd4ef01fbd39350c9)
- Captions are less likely to label an unfamiliar car as a Tesla Model Y. [`40e6d40`](https://github.com/seeARMS/keystone/commit/40e6d40f91085d1b62203a4a96b8883f81cd8577)
- A vehicle sitting in the same spot is less likely to trigger repeated alerts. [`f0ea78e`](https://github.com/seeARMS/keystone/commit/f0ea78e66faa14d72748b49e195044f4db9fc7a6)
- Keystone retries video requests so it can still caption an event if Protect needs time to export it. [`8ffbc37`](https://github.com/seeARMS/keystone/commit/8ffbc377848b39ae2705d21ae242e28bd6b71e73)
- Image descriptions have more time to finish on slower systems. [`5f5d597`](https://github.com/seeARMS/keystone/commit/5f5d5973c42d4f2b31f5907c77fa70f555e01bfc)
- If Intel acceleration returns invalid search data at startup, Keystone switches to the CPU. [`d9aa3d2`](https://github.com/seeARMS/keystone/commit/d9aa3d2fd0a9955ab980eac5231835568f9a2eae)
- Cameras keep hardware decoding after a reconnect so CPU usage stays down. [`e5db107`](https://github.com/seeARMS/keystone/commit/e5db1071ae7261ef94b75744c8647e3ed560b79e)
- Dashboard demo totals keep up with new events as they arrive. [`873f04f`](https://github.com/seeARMS/keystone/commit/873f04fa39915e0b34ca9da6d306311fef7c086d)
- The demo counts all detected faces, including visitors it doesn’t recognize. [`bd8770c`](https://github.com/seeARMS/keystone/commit/bd8770c4a1a3df29d5736ec8c9854ab759b92896)
- The dashboard shows the entire service error so you can read the cause. [`9929d3a`](https://github.com/seeARMS/keystone/commit/9929d3ae5e4cd320f8495f104c845f4e3757c318)
- Model status shows current failures and clears old face errors after recovery. [`b723359`](https://github.com/seeARMS/keystone/commit/b723359919a8c15e234027ac1b44d33fed4aff6f)
- Keystone can restart after repeated GPU failures to get recognition working again. [`381de0a`](https://github.com/seeARMS/keystone/commit/381de0a9405a62bfd86cda6004a6a0abb9c4ae96)
- Old caption errors stop affecting the health indicator once new captions succeed. [`cf1a30f`](https://github.com/seeARMS/keystone/commit/cf1a30ff6ccfa10760ff6ebee687ab8c5027a242)
- Steady background hum is less likely to be mistaken for speech during transcription. [`1e25045`](https://github.com/seeARMS/keystone/commit/1e2504548f833bfe898aca10befdf713ba7621fc)
- Larger models can load on affected Intel graphics devices without triggering a driver error. [`eaf9f7e`](https://github.com/seeARMS/keystone/commit/eaf9f7e1c03768c455010efe73c728dc4a2fd2d6)
- A species identified in a caption is less likely to be replaced with the wrong wildlife tag. [`7ba79aa`](https://github.com/seeARMS/keystone/commit/7ba79aa80dd024a157fc9883b61c22ecc98bcd72)
- Spoken words appear at the right point in the Protect recording. [`80be370`](https://github.com/seeARMS/keystone/commit/80be370f06cc6960e7a274a6ad18f8d01c3043e9)
- Quiet background noise is less likely to trigger a glass-break alarm. [`b5363e5`](https://github.com/seeARMS/keystone/commit/b5363e5fd8e892c287c872f8694ab66a6ba2c6e5)
- Keystone judges sharpness before enlarging a face so a small, clear portrait can still match. [`8ff1a9f`](https://github.com/seeARMS/keystone/commit/8ff1a9f54d20c9c9cc9f0ed8d640c989cd41f481)
- AI Port tracks failed video connections and spaces out retries during camera outages. [`1758cb9`](https://github.com/seeARMS/keystone/commit/1758cb9882633694d18a3d4307908b14987a85d5)
- Searches such as “yesterday’s deliveries” keep both the intended date and the subject. [`1bb3be7`](https://github.com/seeARMS/keystone/commit/1bb3be7a5a73d094b1382b105c08f57934b1777d)
- Docker setup preserves your settings and database password when you run it again. [`22b8f73`](https://github.com/seeARMS/keystone/commit/22b8f736072f27dac1e2223b923dfb46aa7b34bf)
- Clattering dishes and other household sounds are less likely to set off audio alerts. [`38208cf`](https://github.com/seeARMS/keystone/commit/38208cf8077e38c0d38ddc96f82619f6b0e4c147)

### Maintenance

- Keystone checks downloaded models against expected file hashes before using them. [`222d9f1`](https://github.com/seeARMS/keystone/commit/222d9f11e80ca83f902c485356a3917114379f10)
- Protect’s queue separates face enhancement from image indexing so you can see which work is pending. [`bea6c8d`](https://github.com/seeARMS/keystone/commit/bea6c8d355be1342e3e6c46e8517e909ea8880ad)
- Protect reports speech jobs separately so transcription doesn’t inflate the count of images waiting for analysis. [`79d19e1`](https://github.com/seeARMS/keystone/commit/79d19e1f0e225a3abfad1c40d25c1c1c6963ee1a)
- The camera guide explains how Nest cameras can reach Protect through Scrypted. [`ee1f368`](https://github.com/seeARMS/keystone/commit/ee1f3682d410701f8ffad601a33247960d52c61a)
- The compatibility notes list the exact Protect 7.3 and 7.4 versions tested. [`21ee3db`](https://github.com/seeARMS/keystone/commit/21ee3db727e6617de766683eb18230c7ac6c8440)
- The dashboard uses Keystone’s site icon so you can find its tab more easily. [`633c6b6`](https://github.com/seeARMS/keystone/commit/633c6b635b2bf160abc09339bec30b406d057a26)
- Project instructions document the checks contributors must run before shipping changes. [`8cb184c`](https://github.com/seeARMS/keystone/commit/8cb184cbed707c474f62bb802c8e1855f1811120)
- Claude Code follows the same project instructions so edits get the same checks across tools. [`040b6f2`](https://github.com/seeARMS/keystone/commit/040b6f2dc008f630bc01ff5a151ac058aeec3f20)
- Contributors now check for extra processing that could slow down camera analysis. [`c1f2e2f`](https://github.com/seeARMS/keystone/commit/c1f2e2f85f7a58c0a3ec74fe3662503a1c358a39)
- Captions record subjects and their actions separately to keep animal and vehicle tags consistent. [`c7b8563`](https://github.com/seeARMS/keystone/commit/c7b8563d9bdacd3f0774f6cb652414be3cda3b76)
- Search and captions share a vocabulary so the same subject gets a consistent label. [`1c769c7`](https://github.com/seeARMS/keystone/commit/1c769c7edec0acb4454b0849820e0363fe2142f5)

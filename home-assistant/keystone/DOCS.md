# Keystone for Home Assistant OS

## Requirements

- Home Assistant OS on 64-bit x86 (`amd64`) or ARM (`aarch64`), and UniFi Protect 7.3 or later.
- Put the Home Assistant OS host and Protect console on the same LAN for automatic discovery. Use a stable IPv4 address for both, such as a DHCP reservation. A VM needs a bridged LAN adapter for discovery.
- For sizing, start with a host that has 2–4 CPU cores, at least 4 GB total RAM for a light setup, and several GB of free space on its data disk. Leave room for Home Assistant, other apps, downloaded models and the growing search database. A busy Home Assistant host may need 8 GB or more. Keystone uses the `int8` search models in this app to reduce memory use. Find Anything runs on CPU, with no GPU required.
- The host needs internet access during installation to download the image and on first start to fetch the search models. Keystone includes PostgreSQL with pgvector.

## Install and adopt

1. In Home Assistant, go to **Settings → Apps → Install app → ⋮ → Repositories** and add `https://github.com/seeARMS/keystone`.
2. Select **Keystone → Install**. Open **Configuration**, enter the Protect console's IPv4 address, and save. Keep the vision URL blank to start with search only.
3. Start Keystone from **Info** and watch the **Log** tab for startup and model downloads. In **UniFi Protect → UniFi Devices**, find the **AI Key** at your Home Assistant OS host's IP and select **Adopt**. Initial credentials are `ubnt` / `ubnt` if prompted. Protect rotates them during adoption.
4. In Protect, enable **Settings → Intelligence → Basic Object Recognition** and Smart Detections on the camera you want to search. Trigger a new smart detection, then search for it with **Find Anything**. The first query may take longer while the text model loads. Older events are outside this initial test because historical indexing is off by default.

If you use Home Assistant Container, run Keystone separately using [Docker Compose](https://github.com/seeARMS/keystone#docker-compose).

## Configuration

| Option | What to enter |
| --- | --- |
| `controller_ip` | Required. Enter Protect's IPv4 address, for example `192.0.2.10`. |
| `vision_provider` | Defaults to `ollama`. Other choices are `openai-compatible`, `openai`, `anthropic`, and `disabled`. |
| `vision_base_url` | Required for Ollama or a compatible server when using descriptions. For Ollama, use its server URL, for example `http://192.0.2.20:11434`. For an OpenAI-compatible server, use its API base, for example `http://192.0.2.20:1234/v1`. Hosted OpenAI and Anthropic use their public endpoints when this is blank. |
| `vision_model` | A vision-capable model served by the endpoint. Ollama defaults to `qwen3.5:9b`. Enter the exact model ID for other providers when enabling descriptions. |
| `vision_api_key` | Required for OpenAI and Anthropic. For an authenticated local endpoint, choose `openai-compatible` and enter its bearer token. |

Run or host the vision model separately and ensure its endpoint is reachable from Home Assistant OS. After saving a vision configuration and restarting Keystone, enable **AI Summary** in **Protect → Settings → Intelligence**. Search remains local regardless of which vision provider you choose. Event descriptions send selected frames to the configured vision endpoint.

## Host ports and troubleshooting

The app shares the Home Assistant OS host's network so Protect can discover it by LAN broadcast and connect back at the same IP. Home Assistant Core and other apps share these host ports. Free any conflicting port or run Keystone on a dedicated LAN IP using a [separate deployment](https://github.com/seeARMS/keystone#kubernetes--dedicated-ip-deployments).

| Direction | Port | Purpose |
| --- | --- | --- |
| Protect ↔ Home Assistant OS | `10001/UDP` | LAN discovery |
| Protect → Home Assistant OS | `8080/TCP` | AI Key adoption and management over HTTPS |
| Protect → Home Assistant OS | `5432/TCP` | Find Anything's PostgreSQL connection over TLS, restricted to `controller_ip` |
| Home Assistant OS → Protect | `7442–7444/TCP` | Protect control, search and media connections |
| Home Assistant OS loopback | `8088/TCP` | Local Keystone status dashboard |

Home Assistant's usual `8123/TCP` web port is separate. The optional virtual AI Port uses `443/TCP` in other deployments and is off by default here. The status dashboard listens on `127.0.0.1` and stays on the host.

- **The app fails to start:** Open its **Log** tab and check the configuration error or the specific port that failed to bind. A PostgreSQL app listening on `5432/TCP` or a reverse proxy on `8080/TCP` can prevent startup.
- **Protect cannot discover Keystone:** Confirm both hosts share a broadcast domain and UDP `10001` is available. For a routed setup, use Protect's IP adoption with the Home Assistant OS host's IP and allow the connections above. Preserve the Protect console's real source IP for PostgreSQL access.
- **Protect adopts Keystone but Find Anything returns no results:** Check the app log for model download or search connection errors. Confirm the console can reach `5432/TCP`, Basic Object Recognition is enabled, and the camera has generated a new smart detection since adoption.

## Update, back up and verify persistence

Use Home Assistant's app update controls for Keystone. Home Assistant preserves the app's `/data` directory, which includes its configuration, adoption credentials and TLS certificates, search database and downloaded models. Include Keystone in a Home Assistant backup before updating or uninstalling. Home Assistant briefly stops the app while backing it up so the database can be copied consistently.

To check persistence, record an event found by a known query. Restart the app, then repeat the query and confirm the same AI Key is still adopted and the event still appears. Repeat after a Home Assistant app update when a newer version is available.

Report problems in [Keystone's issue tracker](https://github.com/seeARMS/keystone/issues). Keystone is licensed under [Apache 2.0](https://github.com/seeARMS/keystone/blob/main/LICENSE).

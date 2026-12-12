# StoreGuard

Real-time video analytics for a supermarket: it watches your Hikvision
cameras and sends a Telegram alert (with a video clip) when it sees
theft-related actions.

## What it detects

| # | Detection | How it works | Needs training? |
|---|-----------|--------------|-----------------|
| 1 | **People** — every person in the frame is detected and gets an id that is the same on every camera (cross-camera re-identification) | YOLO26 + ByteTrack + appearance ReID | No |
| 2 | **`pocket`** — a shopper takes a product from the shelf and hides it in a pocket / clothes / bag | Action classifier (3D CNN) on person crops | **Yes** |
| 3 | **`exit_no_pay`** — a person spends time at the shelves and then goes to the exit **without** passing the checkout | Pure zone logic (shelf / checkout / exit polygons) | No |
| 4 | **`take_cash`** — an employee takes money out of the register drawer and carries it away | Action classifier (3D CNN) on person crops | **Yes** |

### Two-stage architecture (short)

- **Stage 1 — works out of the box.** YOLO26 detects people, ByteTrack gives
  each person a stable id, and polygon zones that you draw on the frame
  ("shelf…", "checkout", "exit", "register…") drive the `exit_no_pay` logic.
  No training needed.
- **Stage 2 — needs training on YOUR videos.** A 3D CNN
  (torchvision `r3d_18`, pretrained on Kinetics-400) looks at short clips of
  each tracked person and classifies the action: `normal`, `pocket`,
  `take_cash`. You train it once at home on videos from the store cameras,
  then copy the weights file (`models/action.pt`) to the store PC.

Every alert produces three things:

1. A **Telegram message** to your chat (if enabled).
2. A saved **mp4 clip** of the moment: `events/clips/<camera>_<kind>_<time>.mp4`.
3. A line in the **event log**: `events/events.jsonl`.

In the live dashboard (`storeguard dashboard` / the cabinet's Live view) the
same lands under `data/events/`: `clips/*.mp4` plus `events.jsonl`, whose
lines also carry `camera_id`, the store-wide `person_id` (the same person on
every camera) and the cabinet's `cloud_event_id` when the push succeeded.
Repeat alerts are suppressed for 10 s per person, not per camera, so two
different people are never merged into one alert.

The live dashboard also runs `pocket` and `take_cash` as soon as a trained
`models/action.pt` exists. Cabinet cameras
carry zones but no scenario list, so the zones decide: `pocket` on cameras
with a `shelf*` zone (or no zones at all), `take_cash` only on cameras with a
`register*` zone. The dashboard log says at startup whether the model was
found.

## How the whole workflow looks

Because the developer works from another country and only has the
Hik-Connect app, direct camera access from home is **not possible**
(Hik-Connect does not give RTSP over the internet). So the plan is:

1. **Get video files from the store** (see next section) → train the action
   model at home.
2. **Test everything at home** on video files with `--show`.
3. **Deploy the project + trained weights to the store PC**, which is on the
   same LAN/WiFi as the cameras — there RTSP works directly.

## Step 1 — Getting training videos remotely

You cannot pull RTSP from abroad through Hik-Connect. Instead:

- **(a) Ask the store to export recordings.** Recordings live on the
  NVR / camera SD-card. Store staff can export them with **iVMS-4200**
  (Remote Playback → select time range → Download) or download clips from
  the **Hik-Connect album** on a phone. Then they send the files to you via
  cloud storage (Google Drive, Yandex Disk) or Telegram.
- **(b) VERY IMPORTANT — ask staff to act out staged examples on camera.**
  Real theft is rare in recordings, so staged examples are how you get
  training data:
  - **150–300 short examples of `pocket`**: different people, different
    clothes (jackets, hoodies, bags), different shelf locations. Each
    example is just a few seconds: take an item, hide it in a
    pocket/jacket/bag.
  - **150–300 short examples of `take_cash`** at the register: open drawer,
    take cash, carry it away.
  - **Lots of `normal` footage**: regular shopping, regular cashier work,
    from the same cameras.

  The examples must be recorded by the **same cameras** that will run in
  production. Same camera angle = much better accuracy.

## Step 2 — Training at home

Install [uv](https://docs.astral.sh/uv/) and set up the project:

```bash
uv sync
```

Put all training videos in one folder, e.g. `~/store_videos/`.

### 2.1 Label segments (`annotate`)

```bash
uv run storeguard annotate --videos ~/store_videos --out labels.csv
```

A video window opens. Keys:

- `space` — pause / play
- `a` / `d` — jump −1s / +1s, `w` / `s` — jump +10s / −10s
- `m` — mark the **start** of a segment at the current time
- `1` / `2` / `3` — close the segment at the current time and label it
  (`1` = normal, `2` = pocket, `3` = take_cash by default)
- `n` — next video, `q` — quit

Labels are appended to `labels.csv`, so you can stop and continue later.

### 2.2 Cut clips (`make-dataset`)

```bash
uv run storeguard make-dataset --videos ~/store_videos --labels labels.csv --out data/clips
```

For every labeled segment this runs the YOLO person detector, follows the
main (most-visible) person, and writes a small mp4 of letterboxed person
crops — the same crop geometry the classifier sees in production — under
`data/clips/<class>/`, printing a per-class count table at the end.

> Note: the detector weights (`yolo26*.pt`) are downloaded automatically on
> first use (needs internet once). Segments where no person is detected are
> skipped with a warning.

### 2.3 Train (`train`)

```bash
uv run storeguard train --data data/clips --out models/action.pt --epochs 30
```

The best checkpoint (by validation balanced accuracy) is saved to
`models/action.pt`. Training works on CPU and on Apple Silicon (MPS), but is
much faster on an NVIDIA GPU. On CPU expect it to take a while — run it
overnight if needed.

## Step 3 — Testing on video files (before deploying)

You can run the full pipeline on ordinary video files — the `source` of a
camera can be a file path instead of an RTSP URL.

First draw zones on a frame from the test video:

```bash
uv run storeguard draw-zones --source ~/store_videos/hall_test.mp4 --out configs/zones/hall-1.yaml
```

- **left click** — add a polygon vertex
- `n` — finish the polygon and type its name in the terminal
- `u` — undo last vertex, `r` — reset current polygon
- `s` — save all zones to the YAML file and exit, `q` — quit without saving

**Zone names matter** — scenarios find zones by name prefix:

| Name starts with | Meaning | Used by |
|------------------|---------|---------|
| `shelf` (e.g. `shelf-1`, `shelf-dairy`) | shelf area | `exit_no_pay`, `pocket` |
| `checkout` | cashier / payment area | `exit_no_pay` |
| `exit` | exit door area | `exit_no_pay` |
| `register` (e.g. `register-1`) | cash register area | `cashier` |

Then make a test config, e.g. `configs/test.yaml`:

```yaml
cameras:
  - name: hall-test
    source: "/Users/you/store_videos/hall_test.mp4"
    scenarios: [pocket, exit_no_pay]
    zones_file: zones/hall-1.yaml
```

and run with a preview window:

```bash
uv run storeguard run --config configs/test.yaml --show
```

You will see boxes with track ids, your zone polygons, and a red banner when
an event fires. Press `q` in the window (or Ctrl+C in the terminal) to stop.
Check that `events/events.jsonl` and `events/clips/` appear.

## Step 4 — Deploying to the store PC

The store PC is on the same LAN/WiFi as the cameras, so RTSP works there.

### 4.1 Install Python / uv

**Windows** (most likely case):

1. Open PowerShell and install uv:
   ```powershell
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
   uv downloads the right Python (3.11+) by itself.
2. Copy the whole project folder to the PC, e.g. `C:\storeguard\`
   — **including your trained `models\action.pt`**.
3. In the project folder run:
   ```powershell
   cd C:\storeguard
   uv sync
   ```
4. **If the PC has an NVIDIA GPU**: nothing extra to install, no Docker
   needed. `pyproject.toml` already pulls the CUDA 12.8 torch build on
   Windows (PyPI only has CPU-only torch for Windows). It needs an NVIDIA
   driver **570 or newer** (check with `nvidia-smi`). Check it once:

   ```powershell
   .\make.ps1 gpu-check
   ```

   It must print `OK: detection will run on the GPU - <your card>`. If the
   PC still has the old CPU-only torch, `gpu-check` re-installs the CUDA
   build by itself (one-time ~3 GB download). `.\make.ps1 serve`, `dashboard` and
   `.\make.ps1 run` run the same check before starting. In the dashboard
   log, look for `Detector device: cuda (...)`.
5. **Is the PC keeping up with the cameras?** While StoreGuard runs
   (`serve` or in the background), in another terminal:

   ```powershell
   .\make.ps1 load
   ```

   It prints how busy the CPU, memory, graphics card and detector are, and
   per camera how many frames a second it sends, how many are looked at and
   how many go through the detector — and says what is at its limit, if
   anything. (`uv run storeguard load --watch` keeps refreshing; the same
   numbers go to the log every 5 minutes.) A camera that shows nobody and
   where nothing moves goes through the detector only about once a second.
6. **RAM.** Each camera's video decoder uses 2 threads (about 70 MB for a
   4 MP stream); `STOREGUARD_DECODER_THREADS` in `.env` changes that. FFmpeg
   would otherwise start one thread per CPU core, ~400 MB per camera on a
   28-core PC. Docker Desktop's Linux VM (`vmmem` / `vmmemWSL`) only needs a
   little memory for Postgres but may take up to half of the PC's RAM over
   time; cap it with a file `%UserProfile%\.wslconfig` containing

   ```ini
   [wsl2]
   memory=2GB
   ```

   then run `wsl --shutdown` and start Docker Desktop again.

**Linux**: same idea — `curl -LsSf https://astral.sh/uv/install.sh | sh`
(this installs `uv` into `~/.local/bin` of the current user), copy the
project to e.g. `/opt/storeguard`, then `uv sync`. For an NVIDIA GPU on
Linux no extra step is needed — the default torch wheels already bundle
CUDA.

> Note: on the first `run`, ultralytics downloads the YOLO weights
> (`yolo26m.pt` on GPU, `yolo26n.pt` on CPU) and the ReID model
> `yolo26n-reid.onnx` automatically (needs internet once). If the store PC
> is offline, copy those files from a machine that has them into the
> project folder too.

### 4.2 Camera RTSP URLs

Ask the store admin for each camera's **local IP address** and the
**camera / NVR password**. The Hikvision RTSP URL format is:

```
rtsp://user:password@CAMERA_IP:554/Streaming/Channels/101
```

- `101` = camera 1, main stream (full quality)
- `102` = camera 1, substream (lower quality — lighter on CPU)
- On an NVR, channels go `101`, `201`, `301`, … (`201` = camera 2 main
  stream, etc.)
- **If the password contains special characters** (`@`, `/`, `:`, `?`, `#`,
  `&`, `%` — common with Hikvision's forced strong passwords), they must be
  **percent-encoded** in the URL: `@` → `%40`, `/` → `%2F`, `:` → `%3A`,
  `?` → `%3F`, `#` → `%23`, `&` → `%26`, `%` → `%25`. E.g. the password
  `Pa@ss/1` becomes `rtsp://admin:Pa%40ss%2F1@192.168.1.64:554/…`.
  Alternatively set a camera password without such characters.
- **A wrong URL fails silently**: after the one-time "Camera started"
  banner the stream just retries forever and no detections or errors ever
  appear — the system looks healthy while doing nothing. So always test
  each URL first.

Test a URL quickly with VLC (Media → Open Network Stream) on the store PC.

### 4.3 Draw zones for each real camera

```powershell
uv run storeguard draw-zones --source "rtsp://admin:PASSWORD@192.168.1.64:554/Streaming/Channels/101" --out configs/zones/hall-1.yaml
```

Repeat for every camera. Remember the name prefixes (`shelf…`, `checkout`,
`exit`, `register…`).

### 4.4 Fill the config

Create `configs/storeguard.yaml` (a full realistic example — also see
`configs/example.yaml`):

```yaml
detector:
  model: auto           # yolo26m on CUDA, yolo26s on MPS, yolo26n on CPU
  conf: 0.45            # score to keep matching a person to their track
  new_track_conf: 0.6   # score needed to start a new person (fewer false people)
  imgsz: 640
  device: auto          # auto -> cuda if available, else mps, else cpu
reid:                   # same person id on every camera
  enabled: true
  threshold: 0.6        # raise if different people share an id
action:
  weights: models/action.pt
  clip_len: 16
  stride: 2
  size: 112
  classes: [normal, pocket, take_cash]
  thresholds: {pocket: 0.75, take_cash: 0.80}
telegram:
  enabled: true
  bot_token: "123456789:AAF...your-token..."
  chat_id: "987654321"
# HTTP webhook — POST JSON when someone exits without paying
notify:
  enabled: true
  url: "https://api.yourstore.com/v1/storeguard/alerts"
  kinds: [exit_no_pay]
  headers:
    Authorization: "Bearer YOUR_TOKEN"
  timeout_sec: 10
events_dir: events
process_every: 2        # process every 2nd frame — good CPU relief
cameras:
  - name: hall-1
    source: "rtsp://admin:PASSWORD@192.168.1.64:554/Streaming/Channels/101"
    scenarios: [pocket, exit_no_pay]
    zones_file: zones/hall-1.yaml
  - name: cashier-1
    source: "rtsp://admin:PASSWORD@192.168.1.65:554/Streaming/Channels/101"
    scenarios: [cashier]
    zones_file: zones/cashier-1.yaml
```

Tips:

- `zones_file` paths are resolved **relative to the config file folder**.
- If false alarms are too frequent, raise the thresholds
  (e.g. `pocket: 0.85`); if it misses events, lower them.

### 4.5 Test, then run headless

Test with a window first (on the store PC, with a monitor connected):

```powershell
uv run storeguard run --config configs/storeguard.yaml --show
```

If alerts arrive in Telegram — run it headless (no `--show`):

```powershell
uv run storeguard run --config configs/storeguard.yaml
```

### 4.6 Run in the background and start with Windows

One command sets everything up (run it in PowerShell in the project folder,
with Docker Desktop installed):

```powershell
.\make.ps1 autostart-install
```

From then on, every time Windows signs in, a hidden background task:

1. starts **Docker Desktop** if it isn't running and waits for it,
2. starts the **Postgres** container,
3. applies database migrations,
4. runs the **control panel + live detection** on http://127.0.0.1:8000,
   and restarts it within 10 s if it ever stops.

No window stays open. Logs go to `logs\` (`storeguard-<date>.log` for the
start-up steps, `app-<date>.log` for the app; 14 days are kept). The install
step also runs `uv sync` once and writes a random `STOREGUARD_SECRET_KEY` to
`.env` if there isn't one.

| Command | What |
|---|---|
| `.\make.ps1 bg-status` | is the task running / does the app answer |
| `.\make.ps1 bg-logs` | follow the app log |
| `.\make.ps1 bg-stop` / `bg-start` | stop / start it now (it still starts at the next sign-in) |
| `.\make.ps1 autostart-remove` | stop it and remove the autostart |

**Open the panel from other PCs in the store:** install with
`.\make.ps1 autostart-install -BindHost 0.0.0.0`, then allow port 8000 in
Windows Firewall (`New-NetFirewallRule -DisplayName "StoreGuard" -Direction Inbound -LocalPort 8000 -Protocol TCP -Action Allow`,
as administrator).

**Keep the PC always on, and start everything after a restart with nobody
touching it:** double-click **`setup-store-pc.bat`** in the project folder
(it asks for administrator rights; or run `.\make.ps1 store-pc-setup`). It
asks for this Windows user's password once, then:

| | What it does |
|---|---|
| Automatic sign-in | Windows signs this user in after a restart (Docker Desktop only runs in a signed-in session). The password is checked, then kept encrypted by Windows, as Sysinternals Autologon does, and set not to expire. The screen locks right after; the cameras and the panel keep running behind the lock. If you change the Windows password, run the setup again. |
| Never sleeps | No sleep or hibernation; fast startup off, so a restart is a real restart. |
| Windows Update | Restarts for updates only between 23:00 and 06:00, and everything comes back by itself in 2-3 minutes. Updates themselves still install. |
| Power plan "StoreGuard 24/7" | A copy of Ultimate Performance: CPU at full speed, no PCIe power saving (GPU), no USB power saving, disks never stop. |
| StoreGuard priority | The background task runs at normal priority. Task Scheduler's default is "below normal", which Docker and the app inherited. |
| Crash windows | A crashed program closes at once instead of waiting on "has stopped working", so StoreGuard's automatic restart kicks in. |
| StoreGuard task | Installed (`autostart-install`) if it isn't yet. |
| TeamViewer | Its service set to start with Windows, so remote access survives a restart (also tick TeamViewer → Options → General → "Start TeamViewer with Windows"). |

It prints a table of what worked, offers a test restart, and is safe to run
again. `setup-store-pc.bat nolock` does the same without locking the
screen; `setup-store-pc.bat undo` (or `.\make.ps1 store-pc-undo`) turns it
all back off. Antivirus and Windows updates themselves are left alone.

One thing it can't do from Windows: in the BIOS / UEFI (Del or F2 at
start-up) set **"Restore on AC Power Loss" → Power On**, so the PC turns
itself back on after a power cut.

Reboot to check: within 2-3 minutes the PC is signed in and locked, and
http://127.0.0.1:8000 opens.

### 4.7 Autostart on Linux (systemd)

Create `/etc/systemd/system/storeguard.service`. Note that the
`curl … astral.sh/uv/install.sh` installer from step 4.1 puts `uv` into
`~/.local/bin` of the user who ran it (not `/usr/local/bin`), so the
service must run as that user and `ExecStart` must use that user's `uv`
path — check the exact location with `which uv`. With a user named
`store`:

```ini
[Unit]
Description=StoreGuard video analytics
After=network-online.target
Wants=network-online.target

[Service]
# The user that installed uv (its copy lives in /home/store/.local/bin).
User=store
WorkingDirectory=/opt/storeguard
ExecStart=/home/store/.local/bin/uv run storeguard run --config configs/storeguard.yaml
Restart=always
RestartSec=10

[Install]
WantedBy=multi-user.target
```

Then:

```bash
sudo systemctl daemon-reload
sudo systemctl enable --now storeguard.service
journalctl -u storeguard -f   # watch the logs
```

## Telegram alerts setup

1. In Telegram, open **@BotFather** → send `/newbot` → choose a name and a
   username → BotFather gives you the **bot token**
   (looks like `123456789:AAF...`).
2. Open a chat with your new bot and press **Start** (send any message).
3. To find your **chat_id**, open in a browser:
   `https://api.telegram.org/bot<YOUR_TOKEN>/getUpdates`
   and look for `"chat":{"id":987654321,...}` in the response.
4. Put the token and chat_id into the config and set `enabled: true`:
   ```yaml
   telegram:
     enabled: true
     bot_token: "123456789:AAF..."
     chat_id: "987654321"
   ```
5. For a group chat (e.g. store security group): add the bot to the group,
   send a message there, and use the group's id from `getUpdates` (it is
   negative, like `-100123456789`).

Each alert is a text message plus the saved mp4 clip of the event.

### Notification API (webhook)

When ``exit_no_pay`` fires (shopper left via exit after shelf dwell without
enough checkout time), storeguard can **POST JSON to your backend**:

```yaml
notify:
  enabled: true
  url: "https://api.yourstore.com/v1/storeguard/alerts"
  kinds: [exit_no_pay]   # or [] for all event kinds
  headers:
    Authorization: "Bearer YOUR_TOKEN"
```

Example body:

```json
{
  "kind": "exit_no_pay",
  "camera": "hall-1",
  "message": "[hall-1] Suspected unpaid exit: person #3 …",
  "ts": 1700000000.0,
  "iso_time": "2023-11-14T22:13:20+00:00",
  "track_id": 3,
  "score": 1.0,
  "extra": {"shelf_dwell_sec": 4.2, "checkout_dwell_sec": 0.1},
  "clip_path": "events/clips/hall-1_exit_no_pay_1700000000.mp4"
}
```

Your API should accept ``POST`` with ``Content-Type: application/json`` and
return 2xx. Failures are logged and never stop the camera pipeline.

## Hardware guidance

- **1–2 cameras**: a modern desktop CPU is enough (`model: auto` uses
  `yolo26n.pt` there). Use
  `process_every: 2` or `3` in the config (process every 2nd–3rd frame).
  Using the camera substream (`…/Channels/102`) also reduces load.
- **4+ cameras**, or if you need faster reaction: use an NVIDIA GPU
  (e.g. **RTX 3050 or better**) and keep `device: auto` / `model: auto`
  (`yolo26m.pt`, far fewer false detections on shelves). All cameras share
  one model on the GPU and are batched together. Verify CUDA with
  `uv run python -c "import torch; print(torch.cuda.is_available())"`.
- RAM: 8 GB minimum, 16 GB comfortable.
- **TensorRT (NVIDIA only):** on a PC with an NVIDIA card, `serve` / `dev`
  install TensorRT and, on the first start, build an FP16 TensorRT engine of
  the detector in the background (a few minutes, once per machine; cached in
  `models/optimized/`). Detection runs on PyTorch until it is ready, then
  switches over by itself — typically 2-3x more frames per second. Build it
  ahead of time and see the speed-up with `.\make.ps1 optimize` (or
  `make optimize`). Turn it off with `detector.optimize: off` in the config.
  Macs and CPU-only PCs keep PyTorch: measured on Apple silicon, CoreML
  export fails for YOLO26 and ONNX/OpenVINO were not a consistent win.

## Legal note

Video monitoring of staff and customers must follow local personal-data
law. In Russia the standard practice is: put up **visible signs** that video
surveillance is in place, and **notify employees in writing** (an order /
addendum acknowledging the monitoring). Discuss the details with the store's
management before going live.

## Command reference

```text
storeguard run          --config configs/storeguard.yaml [--show]
storeguard cloud        --with-dashboard [--port 8000] [--device auto] [--config …]
storeguard dashboard    [--host 127.0.0.1] [--port 8765] [--device auto] [--config …]
storeguard draw-zones   --source <rtsp|video|image> --out configs/zones/cam1.yaml
storeguard annotate     --videos <dir> --out labels.csv [--classes normal,pocket,take_cash]
storeguard make-dataset --videos <dir> --labels labels.csv --out data/clips
storeguard train        --data data/clips --out models/action.pt [--epochs 30] [--batch 8] [--lr 1e-4]
```

### Running everything on one PC (one port)

The control panel stores its data in **Postgres**, which runs in Docker
(only the database — the app itself runs directly on the PC so detection
can use the GPU). Install Docker Desktop once and keep it running.

```bash
make serve                 # Windows: .\make.ps1 serve
```

This starts Postgres (`docker compose up -d db`), applies the database
migrations (`alembic upgrade head`) and runs the control panel and live
detection in one process on **port 8000**:

| Address | What |
|---|---|
| http://127.0.0.1:8000 | control panel (login, cameras, zones, alerts) |
| http://127.0.0.1:8000/live/ | live detection (after login; "Камеры онлайн" in the sidebar) |

While working on the panel's frontend use `make dev` instead: the same
backend plus the Vite dev server with hot reload at http://localhost:5173
(Ctrl+C stops both). When done, `make frontend-build`.

First time: open http://127.0.0.1:8000/register and create the owner account.

Database commands:

| Command | What |
|---|---|
| `make db-up` / `make db-down` | start / stop Postgres (data is kept in the `pgdata` volume) |
| `make migrate` | apply migrations (done automatically by `serve` / `dev`) |
| `make db-shell` | `psql` into the database |

Connection: `postgresql+psycopg://storeguard:storeguard@127.0.0.1:5432/storeguard`.
To change the password or port, set `STOREGUARD_DB_PASSWORD` /
`STOREGUARD_DB_PORT` and `STOREGUARD_DATABASE_URL` in `.env`.

### Control panel (Лайм AI) — what feeds each screen

| Screen | Data comes from |
|---|---|
| Обзор, Аналитика | hourly visitor counts from the cameras (entered → shelves → checkout → paid) + incidents |
| Камеры онлайн | live video with AI boxes, drawn in the browser; event feed |
| Инциденты | every alert; confirm / false alarm here or with the Telegram buttons |
| Сотрудники | people the cameras recognise as staff (by appearance) + their phone / idle time |
| Доступ и роли | users and the permission matrix (Владелец has everything) |
| Настройки | alert thresholds, store hours, Telegram bot + recipients, POS, edge keys |

Zone names decide what a zone does (draw them in *Камеры онлайн → Настройка
камер → Изменить → Зоны*): `checkout …` (касса — paid status, funnel),
`shelf …` (полка — funnel, theft), `exit …` (выход — leaving without paying),
`staff …` (служебная зона: склад, за кассой). An unknown person who keeps
spending time in a `staff` zone shows up under *Сотрудники → Новые лица*;
press **Сотрудник** once and the cameras recognise them from then on. Phone
and idle alerts only fire for recognised staff, within store hours.

"Касса без чека" and "возврат без чека" need receipt data: let the POS POST
each receipt to the address shown in *Настройки → Касса (POS)*. Until
receipts arrive those checks stay off. Pocket / cash-taking detection turns
on by itself once a trained `models/action.pt` exists.

### Detection dashboard (standalone preview)

Upload a video in the browser and watch YOLO person boxes + track ids — or
drop files into ``data/`` and pick them from the dropdown:

```bash
mkdir -p data
# copy your .mp4 into data/
uv run storeguard dashboard
# open http://127.0.0.1:8765 — select from data/, press Start
```

---

## Кратко по-русски

**Что делает система:** находит и отслеживает людей на камерах;
детектирует три события: `pocket` — покупатель прячет товар в
карман/одежду/сумку; `exit_no_pay` — человек побыл у полок и пошёл к выходу
мимо кассы; `take_cash` — сотрудник достаёт деньги из кассы и уносит их.
При событии — сообщение в Telegram + сохранённый mp4-ролик + запись в
журнал `events/events.jsonl`.

**Порядок работы:**

1. **Собрать видео для обучения.** Напрямую по RTSP из другой страны через
   Hik-Connect подключиться нельзя. Попросите магазин выгрузить записи с
   регистратора (iVMS-4200 или альбом Hik-Connect) и прислать их через
   облако/Telegram. Обязательно попросите сотрудников **разыграть примеры
   перед камерами**: 150–300 коротких примеров `pocket` (разные люди,
   одежда, полки) и `take_cash` на кассе, плюс много обычного «нормального»
   видео с тех же камер. Тот же ракурс камеры = заметно выше точность.
2. **Обучение дома:** `storeguard annotate` (разметка клавишами) →
   `storeguard make-dataset` (нарезка клипов) → `storeguard train`
   (обучение, результат — `models/action.pt`).
3. **Проверка дома** на видеофайлах: в конфиге вместо RTSP указать путь к
   файлу и запустить `storeguard run --config configs/test.yaml --show`.
4. **Развёртывание в магазине:** на ПК магазина установить uv (Python
   поставится сам), скопировать проект вместе с `models/action.pt`,
   выполнить `uv sync`. Узнать у администратора IP и пароли камер; формат
   RTSP для Hikvision:
   `rtsp://user:password@IP:554/Streaming/Channels/101` (`102` — субпоток,
   `201` — вторая камера регистратора). Спецсимволы в пароле (`@`, `/`,
   `:`, `?`, `#`, `&`, `%`) нужно percent-кодировать (`@` → `%40` и т.д.) —
   иначе поток молча не откроется. Нарисовать зоны каждой камеры
   (`storeguard draw-zones`; имена зон: `shelf…` — полки, `checkout` —
   касса, `exit` — выход, `register…` — денежный ящик), заполнить
   `configs/storeguard.yaml`, проверить с `--show`, затем запустить без
   окна и настроить автозапуск (Планировщик заданий Windows или systemd).
5. **Telegram:** создать бота через @BotFather, получить токен, узнать свой
   chat_id через `getUpdates`, вписать в конфиг, `enabled: true`.
6. **Железо:** 1–2 камеры — достаточно обычного CPU (`process_every: 2-3`,
   модель `yolo26n`); 4+ камер или быстрее реакция — нужна NVIDIA GPU
   (например, RTX 3050+, драйвер 570+). CUDA-сборка torch для Windows уже
   прописана в `pyproject.toml` (см. шаг 4.1).
7. **Юридически:** повесить таблички о видеонаблюдении и письменно
   уведомить сотрудников — стандартная практика по закону о персональных
   данных.

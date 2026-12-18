# X Spaces Transcriber

Automatically downloads X (Twitter) Spaces, transcribes them with Whisper, and generates summaries of a specific speaker's contributions using Claude.

## What it does

1. **Detects** recent Spaces from a given X account (via Twitter API v2, Playwright, or yt-dlp)
2. **Downloads** the Space audio with yt-dlp
3. **Transcribes** audio with Whisper (`turbo` for scheduled runs, `large-v3` for one-off runs), on the GPU via mlx-whisper (see below)
4. **Summarizes** the target speaker's contributions using Claude (Anthropic API)
5. **Emails** each summary as a formatted HTML message
6. **Alerts** you separately if a ticker on your watchlist gets mentioned (opt-in, off by default)
7. **Syncs** each summary into a Notion database for a searchable archive (optional)

Outputs per Space: `.m4a` audio, `.txt` transcript, `_summary.md` summary, `_summary.json` structured summary, `_run.json` metadata.

### Transcription on Apple Silicon

Transcription runs through **mlx-whisper**, which uses the GPU and Neural Engine via Metal. The previous backend, faster-whisper, is built on CTranslate2 — which has no Metal backend and runs **CPU-only on Apple Silicon** regardless of the device you ask for. That made `large-v3` impractical, which is why the default used to be `base`: the model most likely to mishear a ticker ("NVDA" as "in video").

The default is now `large-v3`. `--model` accepts `tiny`, `base`, `small`, `medium`, `large`, `large-v3`, `turbo` (~2× faster, slightly less accurate), or a full Hugging Face repo path:

```bash
python check_and_run.py --model turbo
```

The scheduled runner, `check_and_run.py`, defaults to `turbo`; `pipeline.py` still defaults to `large-v3`. Once replays were downloaded in full rather than captured live (a 2-hour Space is roughly 100–150 MB, 3,000–4,700 segments), `large-v3` took anywhere from 15 minutes to 3.5 hours per Space and kept the GPU and fans pinned the whole time. Before that fix, runs transcribed only a few minutes of live audio, which is why the load seemed to appear suddenly. Pass `--model large-v3` to go back.

Model weights download from Hugging Face on first use and are cached — `large-v3` is roughly 3 GB, `turbo` about half that. On a machine without mlx-whisper (any non-Apple-Silicon host), the pipeline automatically falls back to faster-whisper on CPU, so nothing breaks; it just runs the way it used to.

Why this couldn't be fixed with a flag, and what the model change actually bought, are laid out in [gpu_transcription_diagram.html](gpu_transcription_diagram.html).

> **Not done here:** seeding Whisper's `initial_prompt` with the watchlist. It reads like an easy accuracy win, but measured against real audio it made large-v3 skip ahead and drop content — including the ticker mentions it was meant to protect. See the comment above `step_transcribe` in [pipeline.py](pipeline.py).

### Structured summaries

Claude returns the summary as JSON against a fixed schema (`SUMMARY_SCHEMA` in [summarize.py](summarize.py)); the markdown you read is rendered from it. Tickers therefore come from a schema-validated `symbol` field rather than a regex over prose, which is what watchlist alerts and the Notion `Tickers` property are driven from — a formatting wobble can no longer silently drop a ticker from an alert.

The two designs are compared in [structured_outputs_diagram.html](structured_outputs_diagram.html). The `_summary.json` sidecar is authoritative for tickers. Summaries generated before this change have no sidecar, so [ticker_alerts.py](ticker_alerts.py) falls back to parsing the markdown and older entries keep working. Pass `structured=False` to `summarize()` for the old free-form behaviour.

### Skipping delivery

Both runners take `--no-deliver`, which processes and summarizes but sends no email, watchlist alert, or Notion sync. Pending sends simply stay queued for a later run. Use it when backfilling a batch you don't want landing in your inbox one message at a time:

```bash
python zoom_ingest.py --no-deliver
```

Delivery itself lives in [deliver.py](deliver.py) and is shared by both runners, driven off the same `output/state.json` — so a Zoom run also retries a Space email that failed earlier, and vice versa.

`check_and_run.py` tracks every successfully processed Space in `output/state.json`, so if a scheduled run is missed (e.g. the laptop was off), the next run catches up on every new Space since the last one processed — not just the latest — bounded by the ~10 most recent Spaces X exposes on the account's profile page.

## Pipeline

```text
  SOURCE A -- check_and_run.py (scheduled)          SOURCE B -- zoom_queue.py / zoom_ingest.py
  +------------------+   +------------------+       +------------------+   +------------------+
  |   1. Download    |-->|  2. Transcribe   |       |    1. Parse      |-->|  2. (no ASR)     |
  |      yt-dlp      |   | mlx-whisper GPU  |       |  vtt_ingest.py   |   |  already text    |
  |   ~100 MB .m4a   |   |  large-v3   NEW  |       |  408 cues -> 69  |   | speaker-labelled |
  +------------------+   +---------+--------+       +------------------+   +---------+--------+
                                   |                                                 |
                                   +------------------+   +----------------------+---+
                                                      |   |
                                            both produce a transcript
                                                      v   v
  +------------------+   +------------------+   +------------------+   +------------------+
  |   3. Summarize   |-->|    4. Deliver    |-->|     5. Alert     |-->|    6. Archive    |
  |  Claude Opus 5   |   |   deliver.py     |   | ticker_alerts.py |   |  notion_sync.py  |
  | structured  NEW  |   | labelled subject |   |                  |   |                  |
  +------------------+   +---------+--------+   +---------+--------+   +---------+--------+
                                   |                      |                      |
                              your inbox            priority ping         Notion database

  NEW = shipped in v2.1 (Zoom .vtt source, GPU transcription, structured summaries)
```

A presentation version of this same diagram is at [pipeline_diagram.html](pipeline_diagram.html). Every `*_diagram.html` in the repo root renders to a 16:9 PNG with `python3 render_diagrams.py`.

## Setup

### Requirements

Python 3.11 or newer — current yt-dlp releases no longer support older versions, and macOS's built-in `/usr/bin/python3` is 3.9. Install one with Homebrew and keep the project's packages in its own environment:

```bash
brew install python@3.12
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/playwright install chromium
```

### Environment variables

Copy `.env.example` to `.env` and fill in your keys:

```
ANTHROPIC_API_KEY=sk-ant-...         # Required for summarization
HF_TOKEN=hf_...                      # Required for speaker diarization
TWITTER_BEARER_TOKEN=AAAA...         # Required for Space auto-detection
COOKIES_FILE=cookies.txt             # Optional: path to Netscape cookies.txt (see below)

SMTP_HOST=smtp.gmail.com             # Required for email delivery
SMTP_PORT=587
SMTP_USER=youraddress@gmail.com      # Gmail address used to send
SMTP_APP_PASSWORD=xxxx xxxx xxxx xxxx
EMAIL_TO=pkamela@gmail.com           # Where summaries get sent (comma-separate for multiple recipients)

WATCHLIST_ALERTS=false               # Optional: 1/true/yes/on to enable ticker alert emails (off by default)
WATCHLIST_FILE=watchlist.txt         # Optional: path to a personal ticker watchlist (see below)

NOTION_TOKEN=secret_...              # Optional: Notion integration token (see below)
NOTION_DATABASE_ID=...               # Optional: Notion database ID (see below)
```

Get a free Twitter Bearer Token at [developer.twitter.com](https://developer.twitter.com/en/portal/dashboard) — create a project → app → Keys and Tokens → Bearer Token.

For email delivery, generate a Gmail **App Password** at [myaccount.google.com/apppasswords](https://myaccount.google.com/apppasswords) (requires 2-factor authentication enabled on the Google account) and use it as `SMTP_APP_PASSWORD` — not your regular Gmail password. Without SMTP configured, the pipeline still runs normally; email sending is skipped and logged rather than failing the run.

### Ticker watchlist alerts (opt-in, off by default)

Alert emails are disabled unless you set `WATCHLIST_ALERTS=true`. With them off you still get the full summary email for every Space, and tickers are still extracted for the Notion `Tickers` property — only the extra alert email is suppressed.

If you only care when a specific stock comes up, copy `watchlist.txt.example` to `watchlist.txt` and list your tickers, one per line (lines starting with `#` are ignored):

```
AAPL
NVDA
TSLA
```

After each Space is summarized, its "Stocks & Tickers Mentioned" section is checked against `watchlist.txt`. When `WATCHLIST_ALERTS` is on, any match triggers a short, separate priority email (e.g. "🔔 $NVDA mentioned — StocksOnSpaces 2026-07-21") in addition to the full summary email — so a match doesn't get buried in a long read. `watchlist.txt` is gitignored (personal data) and re-read fresh on every run, so editing it takes effect on the next scheduled run. Without it configured (or if it's empty/missing), watchlist alerts are skipped and logged, same as unconfigured SMTP.

### Zoom episodes from .vtt transcripts (optional)

Zoom cloud recordings publish an **Audio Transcript** (`.vtt`) alongside the video. `zoom_ingest.py` summarizes an episode straight from that file, which skips the two most expensive stages of the pipeline entirely — there is no multi-GB video to download and no Whisper pass to run — and the transcript arrives with **speaker names already attached**, so Claude works from real attribution instead of inferring who the host is.

Why the transcript rather than the recording: [vtt_vs_download_diagram.html](vtt_vs_download_diagram.html).

1. Download an episode's `.vtt` from its Zoom recording page — or let `zoom_queue.py` fetch it for you (below).
2. Drop it into `transcripts_in/` (created on first run).
3. Run it:

```bash
python zoom_ingest.py
```

Each file becomes `output/zoom-<date>-<title>.txt` (a merged, speaker-labelled transcript) and `output/zoom-<date>-<title>_summary.md`, then flows through the same email → watchlist alert → Notion delivery as a Space. Processed `.vtt` files are **deleted** once the transcript exists in `output/`; pass `--keep` to hold on to them.

The episode date comes from a `YYYY-MM-DD` (or `YYYYMMDD`) in the filename when present, otherwise the file's modification time — so both Zoom's own `GMT20260731-140233_Recording.transcript.vtt` and a hand-renamed `2026-08-07 Episode 36.vtt` work, as does a browser's `… (1).vtt` repeat download (which resolves to the same episode, so it can't be processed twice). Zoom's own names produce a title of just "Recording"; rename the file if you want the episode number in the summary. The focus speaker defaults to whoever has the most airtime, which for a hosted show is the host; override with `--speaker "Name"`.

Zoom emits one cue per breath, so consecutive cues from the same speaker are merged into turns of up to a minute. On a **solo** broadcast — one presenter, questions taken from a text channel rather than out loud — the speaker never changes and rarely pauses, so that one-minute cap is what keeps a usable timestamp on each turn for the summary to cite. Single-speaker episodes are detected automatically and summarized with the "Guest Highlights" section dropped.

```bash
python zoom_ingest.py --dry-run                    # show what would be processed
python vtt_ingest.py <file.vtt> --speakers         # speaking-time breakdown, no API calls
```

Because the transcript is machine-generated, ticker symbols are sometimes mis-transcribed ("in video" for NVDA). The summary prompt used for labelled transcripts tells Claude to correct those where context makes the intended ticker unambiguous, and to flag rather than guess where it doesn't. `transcripts_in/` is gitignored — it holds third-party show content.

### Fetching Zoom recordings automatically

Step 1 above is the only manual part, and `zoom_queue.py` removes it. Paste a share link and its passcode into `zoom_calls_input.txt`:

```
https://us06web.zoom.us/rec/share/<share-token>?startTime=<epoch-ms>
Passcode: <passcode here>
```

then run `python zoom_queue.py` — or let the launchd agent below do it. Each new entry is downloaded, summarized and emailed without further input. The file is append-only: handled links are recorded in `output/state.json` under `zoom_queue`, so old entries are skipped rather than re-processed, and passcodes are never copied into state. `zoom_calls_input.txt` is gitignored; see `zoom_calls_input.txt.example`.

**Why this needs a browser.** yt-dlp cannot download a passcode-protected Zoom recording, and neither can a hand-rolled HTTP client — [zoom_solved_diagram.html](zoom_solved_diagram.html) shows where `--video-password` breaks and what replaced it. Walking the flow manually stops at `share-info` returning `{"componentName": "need-password"}`, and getting past it means reproducing a `meetingId` that **rotates at every hop** plus an OWASP CSRFGuard token minted by a separate `POST /csrf_js`. The `/rec/validate_meet_passwd` endpoint every guide still posts is dead — it answered "This API has been deprecated" when this was first investigated and now just returns a 500. That plumbing is exactly what rotted yt-dlp's extractor, so [zoom_fetch.py](zoom_fetch.py) drives the real page with Playwright instead: Zoom's own JavaScript handles the tokens, cookies and redirects, and we only type the passcode and read `/rec/play/vtt?fid=…&type=transcript`.

Downloads are validated with the same parser the summarizer uses, so a Zoom error page served as HTTP 200 fails fast instead of landing in the inbox as a broken transcript. A failure that isn't worth retrying (wrong passcode) emails you once, and saves the page and a screenshot to `logs/zoom_fail_*.html` / `.png` — Zoom's markup will change eventually, and that dump is what makes the breakage diagnosable. Transient failures retry on the next run, up to three attempts. Summarizing is retried the same way: a downloaded `.vtt` still sitting in `transcripts_in/` means its last ingest failed, so the next run hands it to `zoom_ingest.py` again, up to three attempts, then emails you once.

```bash
python zoom_queue.py --dry-run     # list pending entries, download nothing
python zoom_queue.py --headful     # watch the browser drive the passcode page
python zoom_fetch.py <url> <pass>  # fetch one transcript, nothing else
```

### Disk use

The pipeline keeps a summary (~16 KB) and a transcript (~150 KB) per episode. It used to also keep the downloaded audio — 60–100 MB per Space, never read again once transcribed — which reached 2.9 GB before anything deleted it.

Audio is now discarded as soon as its transcript exists (`--keep-audio` on `check_and_run.py` or `pipeline.py` opts out), and processed `.vtt` files are deleted rather than archived. To sweep up what accumulated earlier:

```bash
python cleanup_output.py           # dry run — show what would go
python cleanup_output.py --apply   # delete it
```

Audio with no transcript beside it is reported and left alone: without the `.txt` it is still the only copy of that episode.

What the sweep reclaimed on this machine is in [disk_cleanup_diagram.html](disk_cleanup_diagram.html).

### Notion sync (optional)

Every generated summary can also be pushed into a Notion database as its own page — a searchable, filterable archive instead of markdown files sitting in `output/`. One-time setup:

1. Create an integration at [notion.so/my-integrations](https://www.notion.so/my-integrations) and copy its **Internal Integration Token** into `NOTION_TOKEN`.
2. Create a Notion database with these properties, named exactly:
   - `Name` (title — the default title property)
   - `Date` (date)
   - `Account` (text)
   - `Speaker` (text)
   - `URL` (url)
   - `Tickers` (multi-select)
3. Share the database with your integration (`•••` menu on the database → Connections → add your integration).
4. Copy the database ID out of the database's URL (the 32-character ID segment) into `NOTION_DATABASE_ID`.

Without `NOTION_TOKEN`/`NOTION_DATABASE_ID` configured, Notion sync is skipped and logged rather than failing the run — same behavior as unconfigured SMTP or an unconfigured watchlist.

### Space discovery: cookies.txt (recommended)

Space auto-detection needs an authenticated x.com session. The pipeline can pull cookies live from a running Chrome (`--cookies-from-browser chrome`), but newer Chrome versions can silently fail to decrypt sensitive session cookies (`auth_token`, `ct0`, `twid`) for automated tools even while you're genuinely logged in — this shows up as "no recent Spaces" even when there are some. A **cookies.txt export** avoids this entirely and is more reliable for an unattended daily run:

1. Install a browser extension that exports cookies in Netscape format, e.g. [Get cookies.txt LOCALLY](https://chromewebstore.google.com/detail/get-cookiestxt-locally/cclelndahbckbenkjhflpdbgdldlbecc).
2. Log in to x.com in Chrome, visit x.com, and export cookies for the `x.com` domain to `cookies.txt` in the project root (`/Users/sam/Claude/x_spaces_transcriber/cookies.txt`).
3. That's it — both `pipeline.py` and `check_and_run.py` auto-detect `./cookies.txt` (or `$COOKIES_FILE` in `.env` for a different path) and prefer it over live Chrome extraction.

`cookies.txt` contains a live session token — it's gitignored, just like `.env`, and should never be committed. Session cookies eventually expire or get invalidated (e.g. by a password change); if discovery starts failing again, just re-export.

## Usage

### One-off: process a specific Space URL

```bash
python pipeline.py --url https://x.com/i/spaces/SPACE_ID
```

### Catch up on and process all new Spaces for an account

```bash
python check_and_run.py
```

Options:
- `--dry-run` — show what would be processed without downloading
- `--account HANDLE` — X handle to watch (default: StocksOnSpaces)
- `--speaker HANDLE` — speaker to focus summary on (default: same as --account)
- `--model SIZE` / `--claude-model MODEL` — same as pipeline.py
- `--cookies-file FILE` — Netscape cookies.txt for x.com (default: `./cookies.txt` or `$COOKIES_FILE` if present)

Discovers the recent Spaces visible on the account's profile, skips any already in `output/state.json`, and processes every new one (oldest first) — so a missed day's Space isn't lost, it's picked up on the next run. Each summary is emailed; a failed send is retried on the next run without re-running the pipeline.

### pipeline.py options

```
--url URL                Space URL to process (overrides auto-detection)
--account HANDLE         X handle to watch (default: stocktalkweekly)
--speaker HANDLE         Speaker to focus summary on (default: same as --account)
--model MODEL            Whisper model: tiny/base/small/medium (default: base)
--output-dir DIR         Output directory (default: ./output)
--cookies-from-browser   Browser for cookies: chrome/firefox/safari
--cookies-file FILE      Netscape cookies.txt for x.com (preferred — see above)
--skip-if-exists         Skip if today's output already exists
```

### Running daily via cron

```cron
0 9 * * * cd /path/to/x_spaces_transcriber && python check_and_run.py >> logs/pipeline.log 2>&1
```

### Running on a timer via launchd (macOS)

Two agents run every five minutes: `com.stocksonspaces.checkrun` for X Spaces and `com.stocksonspaces.zoomqueue` for the Zoom link queue.

```bash
launchctl load -w ~/Library/LaunchAgents/com.stocksonspaces.zoomqueue.plist
```

Both plists run `.venv/bin/python` (not `/usr/bin/python3`), so the scheduled jobs use the same Python and packages as the setup above. Both also set `PATH` explicitly — launchd otherwise supplies only `/usr/bin:/bin:/usr/sbin:/sbin`, which omits Homebrew and hides ffmpeg from yt-dlp.

Because both write `output/state.json`, and a Playwright fetch plus a Claude summarization easily outlasts the five-minute interval, they serialize on `output/state.lock` (`state_lock()` in [pipeline.py](pipeline.py)). Whichever gets there second logs that it skipped the cycle and picks the work up on its next tick. Without that they would eventually read the same state, write it back independently, and silently drop an entry — surfacing later as a duplicate email or a re-summarized episode.

### When a run wedges

Three guards exist because all three failed at once on 2026-09-02, and the
pipeline sat dead for 31 hours:

* **The lock names its owner.** `state.lock` holds the PID of the run that
  owns it. It is opened `a+`, never `w` — truncating before `flock` meant the
  run that *failed* to acquire erased the holder's PID, leaving an empty file
  and no way to tell which process to kill.
* **Downloads are killed when they stop progressing**, not when they run long
  (`DOWNLOAD_STALL_SECONDS`, default 20 min). A Space whose m3u8 is still
  `type=live` makes ffmpeg poll a playlist that never ends; a slow-but-healthy
  download must not be punished for it.
* **Summarization is bounded** by `SUMMARIZE_TIMEOUT` × (`SUMMARIZE_RETRIES` + 1),
  ~40 min by default. Unbounded, one call hung for four hours holding the lock.

Regression tests for all three: `python3 -m unittest discover -s tests -v`.

## Output

```
output/
  <space_id>.txt           # full transcript (audio is deleted once this exists)
  <space_id>_summary.md    # speaker summary
  <space_id>_run.json      # metadata (duration, model, tokens, etc.)
  state.json               # processed Space/episode IDs, delivery status, and the Zoom link queue
  state.lock               # flock target shared by the two scheduled runners
                           # (holds the owning PID while held)
```

`state.json` schema:

```json
{
  "schema_version": 2,
  "last_run": "2026-07-18T21:00:03+00:00",
  "processed": {
    "<space_id>": {
      "url": "https://x.com/i/spaces/...",
      "account": "StocksOnSpaces",
      "speaker": "StocksOnSpaces",
      "file_stem": "stocksonspaces-2026-07-18",
      "summary_path": "output/stocksonspaces-2026-07-18_summary.md",
      "processed_at": "2026-07-18T12:40:29+00:00",
      "email_sent": true,
      "email_sent_at": "2026-07-18T12:41:02+00:00",
      "email_attempts": 1,
      "email_last_error": null,
      "tickers_mentioned": ["AAPL", "NVDA"],
      "watchlist_matches": ["NVDA"],
      "watchlist_alert_sent": true,
      "watchlist_alert_sent_at": "2026-07-18T12:41:05+00:00",
      "watchlist_alert_attempts": 1,
      "watchlist_alert_last_error": null,
      "notion_synced": true,
      "notion_synced_at": "2026-07-18T12:41:07+00:00",
      "notion_page_id": "1a2b3c4d-...",
      "notion_sync_attempts": 1,
      "notion_sync_last_error": null
    }
  }
}
```

A Space is added to `processed` only once download, transcription, and summarization all succeed — a failed pipeline run is retried next time automatically. Email delivery, watchlist alerts, and Notion sync status are each tracked separately per Space, so a bounced/failed send or sync is retried on the next run without redoing any of the pipeline work. Spaces processed before these two features existed are marked as already-done (`watchlist_alert_sent`/`notion_synced: true`) on migration, so upgrading doesn't trigger a burst of retroactive alerts or Notion pages. The same applies while `WATCHLIST_ALERTS` is off: matches are still recorded in `watchlist_matches`, but entries are written with `watchlist_alert_sent: true`, so turning alerts on later doesn't replay everything that came before.

## Notes

- Speaker diarization requires accepting [pyannote's terms](https://huggingface.co/pyannote/speaker-diarization-3.1) on Hugging Face and providing `HF_TOKEN`.
- Without `HF_TOKEN`, the pipeline still transcribes but cannot attribute segments by speaker.
- If the Twitter API is unavailable, the pipeline falls back to Playwright (using `cookies.txt` if present, otherwise local Chrome cookies) and then yt-dlp for Space discovery.
- Email delivery (`email_notify.py`) renders each `_summary.md` to HTML via the `markdown` package and sends it over SMTP with STARTTLS; it never raises — a misconfigured or failing SMTP setup is logged and skipped rather than breaking the pipeline run.
- Ticker extraction (`ticker_alerts.py`) depends on Claude following the `- **$TICKER** — stance — context` bullet format requested in `summarize.py`'s prompts; summaries generated before this format was introduced won't parse and simply yield no tickers.
- Notion sync (`notion_sync.py`) talks to the Notion REST API directly via `urllib` (no extra dependency) and converts each summary's headings/bullets into Notion blocks, paginating in batches of 100 for longer summaries.

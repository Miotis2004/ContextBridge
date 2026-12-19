# Studio and Mini pilot

Run the controller on the Mini. The worker runs as your existing Studio login
through SSH, opens no network listener and exits after each command. The Studio
performs inference and filesystem operations. The Mini builds the model prompt,
selects previous records and interprets edit proposals. No model files go to the
Mini. Source and requested history cross the encrypted connection.

The Studio uses these paths on the mounted Samsung 970 EVO Plus volume.

- Development/PROJECT for an existing project, or a unique smoke directory
- AI/ContextBridge/Sessions/tasks.sqlite3 for persistent project and session records
- AI/Models/LMStudio/mlx-community for the unmodified E003E checkpoint

## Install from the checked-out branch on the Studio

Run in the repository root. Rerun the copy step when changing worker versions.
Only the named files in the dedicated worker directory are replaced.

```sh
py="$HOME/.venvs/contextbridge-e003e/bin/python"
"$py" -m unittest discover -v
mkdir -p "$HOME/.contextbridge/worker"
cp e003c.py e003e.py e003f.py studio_workspace.py mini.py "$HOME/.contextbridge/worker/"
ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

Keep Remote Login enabled for your Studio account. The Mini must be able to
access the Studio using ordinary SSH independently of oMLX. On first connection,
compare the ED25519 fingerprint with the Studio output before accepting it.
Stop if a previously trusted host key changed unexpectedly.

## Mini, Python 3.9 or newer

```sh
mkdir -p "$HOME/ContextBridge"
cd "$HOME/ContextBridge"
ssh -b 10.10.10.2 -o HostKeyAlgorithms=ssh-ed25519 ronaldjoubert@10.10.10.1 'echo Studio-ready'
scp -o BindAddress=10.10.10.2 ronaldjoubert@10.10.10.1:.contextbridge/worker/mini.py .
python3 mini.py smoke
```

Smoke does not load a model. It creates a fresh project with sample.py, checks
Python syntax without executing it, applies a known fixture, verifies file bytes
and confirms a journal entry. Keep the project name from the JSON. If macOS
denies access to the volume, check removable-volume access for the Studio SSH
session. Do not relocate the project into the home directory to mask a failure.

## E003F on the Studio

Quit other inference servers and save work first. This is a 32.8 GiB checkpoint
on a 36 GB machine. Lazy loading can defer allocations to generation. Monitor
Activity Monitor and stop with Control-C if pressure becomes excessive. A killed
process may leave an empty report. Use one inference request at a time.

```sh
"$HOME/.venvs/contextbridge-e003e/bin/python" e003f.py > e003f.json
```

A generated result means nonempty text from a greedy prompt capped at 32 tokens.
Inspect the answer, stage timings and MLX allocations. This does not establish
long-context performance, exact parity with oMLX or MTP execution. The loader
uses local files and native defaults. No checkpoint conversion or KV offload.

## Use the smoke project from the Mini after E003F succeeds

Replace the example project with the name returned by smoke.

```sh
project=ContextBridgeSmoke-REPLACE
python3 mini.py --project "$project" read sample.py
python3 mini.py --project "$project" ask sample.py "What does this function return?"
python3 mini.py --project "$project" history
python3 mini.py --project "$project" edit sample.py "Add type hints and a short docstring."
```

Review the complete proposed replacement using its numeric ID. Only run apply
after review. The example numbers below must be replaced by actual IDs.

```sh
python3 mini.py --project "$project" event 6
python3 mini.py --project "$project" apply 6
python3 mini.py --project "$project" history square
python3 mini.py --project "$project" ask sample.py "What changed since the earlier version?" --recall 6
```

Use --session NAME before the action to isolate tasks. History returns the latest
20 case-insensitive matches. Event records retain full submitted prompts, model
responses, proposed source before/after and apply receipts. A request without
a response may indicate interruption. Check the actual file before retrying.
Stored history is plaintext on the SSD. Use trusted projects and protect the
volume. Avoid secrets. Recall is explicit and selected records count toward the
64 KiB input budget. There is no automatic summarization or eviction.

The pilot supports one UTF-8 file up to 32 KiB per request and simple relative
names. Hidden paths, traversal and symlinks are refused. Parent directories must
already exist. Editing requires one complete fenced code block. Inspect line
endings, permissions and any extended metadata before using on real projects.
Replacement uses a temporary file and rename, which can drop extended attributes.
Use a clean Git working tree and one writer. The stale-content check is not a
lock against simultaneous local changes. This is a trusted-user tool, not an
SSH sandbox. No generated code runs automatically. There is no build runner,
always-on model process, Hermes integration or live remote KV storage yet.

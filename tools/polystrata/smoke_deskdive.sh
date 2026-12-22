#!/usr/bin/env bash
# Exercise a real click on a private, synthetic X11 display. The only endpoint
# used by the supplied DeskDive config is the local KVMem Chat service.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
client=$(command -v "${DESKDIVE:-deskdive}") || { echo "DeskDive v0.4.0 is required" >&2; exit 1; }
client=$(realpath "$client")
work=$(mktemp -d)
trap 'rm -rf -- "$work"' EXIT
mkdir -m 700 "$work/run"
sed 's/^execution_mode = "dry_run"$/execution_mode = "standard"/' "$here/deskdive.toml" > "$work/test.toml"
cd "$work"
env -i PATH="$PATH" LANG=C.UTF-8 USER="$(id -un)" HOME="$work" XDG_RUNTIME_DIR="$work/run" \
  NO_PROXY=127.0.0.1,localhost xvfb-run -a -s '-screen 0 1024x576x24 -nolisten tcp' \
  bash -s -- "$client" <<'TEST'
set -eu
python3 -u - <<'PY' &
import tkinter as tk
from pathlib import Path

root = tk.Tk()
root.geometry("1024x576+0+0")
root.configure(bg="#eef2f7")
root.title("Inventory")
label = tk.Label(root, font=("DejaVu Sans", 58, "bold"), bg="#ead9fa", fg="#0e2d48",
                 text="VIOLET 5837", padx=42, pady=45)
label.pack(pady=45)

def advance():
    label.configure(text="CORAL 9264", bg="#ffd5cf")
    button.configure(state="disabled")
    Path("advanced").touch()

button = tk.Button(root, text="Next item", font=("DejaVu Sans", 35), padx=80, pady=25,
                   command=advance, bg="#143461", fg="white")
button.pack()
root.update()
Path("ready").touch()
root.mainloop()
PY
window=$!
trap 'kill "$window" 2>/dev/null || true' EXIT
for i in {1..50}; do
    if test -f ready; then break; fi
    sleep 0.1
done
test -f ready || { echo "Unable to start the Tk fixture" >&2; exit 1; }
prompt='Click the Next item button exactly once. After clicking, use wait once for 600 ms to let the screen settle. Read the first and last screenshots carefully. The four digit codes are random. Reply with only the OLD and NEW codes separated by one space. Do not say the numbers before the click.'
(sleep 16; printf 'quit\n') | timeout 30 "$1" --config test.toml --session x11 run \
  --text-only --headless --prompt "$prompt" >reply.txt 2>&1 || { cat reply.txt; exit 1; }
cat reply.txt
test -f advanced || { echo "The button did not fire" >&2; exit 1; }
grep -qx '5837 9264' reply.txt || { echo "Expected both codes from the screenshots" >&2; exit 1; }
TEST

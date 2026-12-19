#!/bin/bash
# Run once per direction from a macOS Terminal. Does not require sudo.
set -euo pipefail
umask 077
case "${1:-}" in
  studio) src=10.10.10.1; dst=10.10.10.2 ;;
  mini)   src=10.10.10.2; dst=10.10.10.1 ;;
  *) echo "Usage: bash bridge-ssh.sh studio|mini [--check]" >&2; exit 2 ;;
esac
[[ $# == 1 || ( $# == 2 && $2 == --check ) ]] || exit 2
if ! /sbin/ifconfig bridge0 | grep -F "inet $src " >/dev/null ||
   ! /sbin/route -n get "$dst" | grep -Eq 'interface: bridge0[[:space:]]*$'; then
    echo "Expected $src on bridge0 with a Thunderbolt route to $dst. Check role and link." >&2
    exit 1
fi
peer="ronaldjoubert@$dst"
dir="$HOME/.ssh"
key="$dir/contextbridge_$1"
conf="$dir/config"
opts=(-T -b "$src" -o ConnectTimeout=10 -o ControlPath=none -o ForwardAgent=no -o ClearAllForwardings=yes)
verify() {
    /usr/bin/ssh "${opts[@]}" -o BatchMode=yes -o PreferredAuthentications=publickey \
        -o StrictHostKeyChecking=yes "$peer" 'echo "Public-key login OK: $SSH_CONNECTION"'
}
if [[ ${2:-} == --check ]]; then verify; exit; fi
mkdir -p "$dir"
chmod 700 "$dir"
for f in "$key" "$key.pub" "$conf"; do
    if [[ -L "$f" || ( -e "$f" && ! -f "$f" ) ]]; then
        echo "Refusing symlink or non-file $f" >&2; exit 1
    fi
done
if [[ ! -e "$key" && ! -e "$key.pub" ]]; then
    echo "Choose a nonempty passphrase for this Mac's dedicated SSH key."
    /usr/bin/ssh-keygen -t ed25519 -f "$key" -C "contextbridge-$1"
fi
[[ -s "$key" && -s "$key.pub" ]] || { echo "Incomplete key pair: $key" >&2; exit 1; }
if /usr/bin/ssh-keygen -y -P '' -f "$key" >/dev/null 2>&1; then
    echo "Set a key passphrase with /usr/bin/ssh-keygen -p -f $key and rerun." >&2
    exit 1
fi
/usr/bin/ssh-add --apple-use-keychain "$key"
read -r kind data _ < "$key.pub"
[[ $kind == ssh-ed25519 && $data =~ ^[A-Za-z0-9+/=]+$ ]] || exit 1
/usr/bin/ssh-add -L | awk '{print $1,$2}' | grep -Fx "$kind $data" >/dev/null ||
    { echo "The public key does not match a loaded identity." >&2; exit 1; }
# Only send the public key. The remote shell checks the source and appends once.
printf '%s\n' "from=\"$src\",no-agent-forwarding,no-port-forwarding,no-X11-forwarding $kind $data contextbridge-$1" |
    /usr/bin/ssh "${opts[@]}" -o StrictHostKeyChecking=ask -o HostKeyAlgorithms=ssh-ed25519 \
      "$peer" "expected=$src; "'set -eu
        [ "${SSH_CONNECTION%% *}" = "$expected" ] || exit 1
        umask 077
        mkdir -p "$HOME/.ssh"
        chmod 700 "$HOME/.ssh"
        file="$HOME/.ssh/authorized_keys"
        [ ! -L "$file" ] || exit 1
        [ ! -e "$file" ] || [ -f "$file" ] || exit 1
        IFS= read -r line
        touch "$file"
        chmod 600 "$file"
        if ! grep -Fqx "$line" "$file"; then
            printf "\n%s\n" "$line" >> "$file"
        fi'
marker="# ContextBridge $src to $dst"
if [[ ! -f "$conf" ]] || ! grep -Fqx "$marker" "$conf"; then
    tmp=$(mktemp "$dir/cb-config.XXXXXXXX")
    trap 'rm -f "$tmp"' EXIT
    {
        printf '%s\n' "$marker" "Host $dst" "    IdentityFile ~/.ssh/contextbridge_$1" \
            "    IdentitiesOnly yes" "    BindAddress $src" "    AddKeysToAgent yes" \
            "    UseKeychain yes" "    StrictHostKeyChecking yes" "# End ContextBridge" "Host *"
        if [[ -f "$conf" ]]; then cat "$conf"; fi
    } > "$tmp"
    /usr/bin/ssh -G -F "$tmp" "$peer" >/dev/null
    if [[ -f "$conf" ]]; then
        backup=$(mktemp "$dir/config.before-contextbridge.XXXXXXXX")
        cat "$conf" > "$backup"
        echo "Previous SSH config: $backup"
    fi
    mv "$tmp" "$conf"
fi
verify

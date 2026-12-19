# ContextBridge SSH setup

This is optional and independent of oMLX pairing. Run from the checked-out
repository on the Studio. Use the built-in macOS SSH clients on both Macs.
The local accounts are ronaldjoubert. Remote Login must already be available.
Check the host fingerprint on each Mac in its own Terminal before accepting a
new fingerprint on its peer. Stop if a trusted host key unexpectedly changes.

```sh
/usr/bin/ssh-keygen -lf /etc/ssh/ssh_host_ed25519_key.pub
```

On the Studio run the following.

```sh
bash bridge-ssh.sh studio
/usr/bin/scp bridge-ssh.sh ronaldjoubert@10.10.10.2:bridge-ssh.sh
```

On the Mini run the following.

```sh
cd "$HOME"
bash bridge-ssh.sh mini
```

Choose a nonempty key passphrase per direction. Enter it again for Apple's
ssh-add when prompted. The destination account may require its Mac login
password once per setup. Neither password is saved by this script. Keychain
stores the SSH key passphrase. Only the public key crosses the bridge.
The private keys are ~/.ssh/contextbridge_studio and ~/.ssh/contextbridge_mini
on their respective originating machines. Do not copy those files.

Each setup verifies the local address, bridge route and source seen by the
peer. It appends a source-restricted key to the peer's authorized_keys, with
agent, port and X11 forwarding disabled for that key. This still grants shell
access as the destination account, including executing commands and transferring
files. It is not limited to this repository. No SSH daemon settings are changed.

The script prepends a Host stanza for the peer's exact IP in ~/.ssh/config
and saves a backup if a config already exists. Review custom Match, Include,
proxy or existing identity settings before use. It keeps all other entries.
No shared SSH master or open connection is required. The scripts already use
these IPs. Other addresses, Screen Sharing, sudo and GitHub are unaffected.

Both setup runs finish with a noninteractive public-key test. Repeat from a
fresh login using bash bridge-ssh.sh studio --check on the Studio and
bash bridge-ssh.sh mini --check on the Mini. If Keychain is locked, unlock
it first. The setup can be repeated after an interruption.

## Revoke access

On each destination, remove only the line ending in contextbridge-studio
or contextbridge-mini for the originating machine from ~/.ssh/authorized_keys.
On the originating Mac remove the corresponding generated section in
~/.ssh/config from the ContextBridge marker through its inserted Host * line.
Retain all unrelated entries. Remove that key from the agent with
/usr/bin/ssh-add -d followed by its private key path and remove its saved
passphrase from Keychain Access. Keep any key files still used elsewhere.

## Separate E003F diagnostic

On the Studio run python3 e003f_audit.py > e003f-audit.json from the repo.
This lists local Python file hashes and loader declarations. It never imports
checkpoint code, changes the trust flag or loads weights. Hashes alone do not
establish trust. The actual code still needs review.

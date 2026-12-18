# handy-keys, patched for SelTranslate

This is [handy-keys](https://github.com/handy-computer/handy-keys) 0.3.6 from
crates.io (MIT, see `LICENSE`), used through `[patch.crates-io]` in
`src-tauri/Cargo.toml`.

## Patch

The Windows keyboard hook decided whether to block a regular key on every
event, by the modifiers held at that moment. When the modifiers changed in the
middle of a press, the app could see a key's press but not its release:

    Space↓ (passes: no Ctrl yet)  Ctrl↓  Space↑ (Ctrl+Space bound: blocked)

Space then stayed down in the focused app and in the system key state. In
Photoshop the spring-loaded Hand/Zoom tool stayed on and the brush stopped
painting. Ctrl+Alt+Space with Alt released first, and Escape pressed before
the cancel hotkey was registered, hit the same hole.

Now the decision is made on the press and the release follows it
(`KeyPresses` in `src/platform/state.rs`, used by
`src/platform/windows/listener.rs`), as upstream already does for modifiers
(#40) and on macOS (#41).

## Removing it

Once a handy-keys release includes this fix for Windows (tracked in
[handy-computer/handy-keys#46](https://github.com/handy-computer/handy-keys/pull/46)):
delete this folder and the `handy-keys` line under `[patch.crates-io]`, then
bump `handy-keys` in `[dependencies]`.

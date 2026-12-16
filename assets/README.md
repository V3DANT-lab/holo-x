# HOLO-X Assets

This folder is reserved for static visual assets (logos, icons, sound
effects, fonts) that a future revision of HOLO-X may load at runtime.

Currently HOLO-X renders all of its graphics procedurally with OpenCV
drawing functions, so no external assets are required to run the
application.

Suggested future additions:

- `logo.png`        Brand mark shown on the startup splash.
- `font/*.ttf`       A monospace display font for the HUD if you want to
                    move away from OpenCV's built-in Hershey fonts.
- `sounds/*.wav`    Optional gesture confirmation blips.

Place files here and reference them from `config.py`.

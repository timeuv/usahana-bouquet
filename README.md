# Usahana Rose Bouquet

Interactive 3D white & pink rose bouquet with Usahana — generated procedurally in **Python + NumPy** (`bouquet.py`) and rendered at 60 FPS on mobile and desktop via **WebGL**.

## Files
- `bouquet.py` — Procedural 3D Python + NumPy generator (exports `scene.bin`)
- `scene.bin` — Compact binary 3D vertex buffer for instant WebGL loading on mobile
- `index.html` — Fullscreen interactive 60 FPS WebGL canvas (360° orbit + pinch/wheel zoom)
- `app.py` — Lightweight local Python HTTP server

## Local Run
```bash
python3 bouquet.py   # Regenerate scene.bin from Python + NumPy
python3 app.py       # Preview at http://127.0.0.1:8000/
```

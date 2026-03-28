# Frontend assets

This folder is for raw assets (inputs) used to build the static frontend background.

- Put your source image here as `frontend_source.png` (or .jpg/.jpeg/.webp).
  - Then run the extractor to remove the foreground object and generate the site background.

Generate the background image:

```bash
python tools/prepare_frontend_background.py assets\\frontend_source.png --output frontend\\assets\\background.png
```

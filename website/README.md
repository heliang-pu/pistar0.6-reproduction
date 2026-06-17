# FMC3-RobotLab Project Website

This folder contains the static project webpage for FMC3-RobotLab.

## Files

- `index.html`: page structure and content
- `styles.css`: visual system and responsive layout
- `app.js`: chart rendering, reveal animation, interaction, language/theme switching
- `assets/images`: shared static images used by website and root README
- `assets/gifs`: shared GIF gallery used by website and root README
- `assets/videos`: local mp4 files used when a website preview needs video media

## Local Preview

From repo root:

```bash
cd website
python -m http.server 8000
```

Open `http://localhost:8000`.

## UI Controls

- Language switch: `EN` / `中` in the top-right corner
- Theme switch: `Day` / `Night` in the top-right corner
- Preferences persist via `localStorage` (`fmc3_robotlab_lang`, `fmc3_robotlab_theme`)

## Replace Visual Media

The website and root README share media under `assets/`:

- `assets/images/*`
- `assets/gifs/*`

## Replace Curve Data

Edit `metrics` in `app.js`:

- `value.points`
- `advantage.points`
- `success.points`

Each array corresponds to rounds `R1 ... R8` in the chart.

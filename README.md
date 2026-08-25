# geotech-reliability web app (local)

A simple web interface for the `geotech-reliability` slope reliability
calculator. Runs entirely on your own machine.

## Setup

From this folder (`geotech-webapp/backend`), with your Python virtual
environment activated:

```
pip install -r requirements.txt
```

## Run

```
uvicorn main:app --reload
```

Then open your browser to:

```
http://127.0.0.1:8000
```

## What it does

The page lets you enter slope geometry and soil properties (with
uncertainty, expressed as mean + coefficient of variation) and runs the
actual `geotech_reliability` Python package's Monte Carlo and FORM
reliability engines, showing the probability of failure and reliability
index computed both ways.

## Notes

- This copies the `geotech_reliability` package directly into
  `backend/geotech_reliability/` so the web app is self-contained. If you
  update the main `geotech-reliability` project, copy the updated
  `src/geotech_reliability/` folder over this one to pick up the changes.
- This is a local development server (`--reload` is for convenience while
  editing). It is not configured for public internet deployment.

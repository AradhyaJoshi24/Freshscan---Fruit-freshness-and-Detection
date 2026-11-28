# Deploying FreshScan

The code needs no GPU, no database and no secrets. It only needs Python and the four libraries in `requirements.txt`.

## Option 1: Streamlit Community Cloud (free, easiest)

1. Create a free GitHub account and a new **public** repository (for example `freshscan`).
2. Upload the **contents** of this folder to the repository (not the folder itself), so that `app.py` is at the top level:
   `app.py`, `fruit.py`, `requirements.txt`, `README.md`, `.streamlit/config.toml`, `tests/`.
   Do not upload `venv` or `__pycache__` (the `.gitignore` already excludes them).
3. Go to https://share.streamlit.io and sign in with GitHub.
4. Click **Create app**, choose your repository and branch (`main`), and set **Main file path** to `app.py`.
5. Under **Advanced settings** choose Python 3.11 (or 3.12), then click **Deploy**.
6. After a few minutes you get a public link like `https://your-app-name.streamlit.app`. Open it and upload a fruit photo to check.

If the build fails, open the logs. A common fix is to change the Python version in Advanced settings.

## Option 2: Docker (any server)

```
docker build -t freshscan .
docker run -p 8501:8501 freshscan
```
Then open http://localhost:8501. (The Dockerfile is provided but has not been test-built by the author.)

## Option 3: Run locally (Windows PowerShell)

```
python -m venv venv
venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

## Notes
- Uploaded images are processed in memory and not saved anywhere by the app.
- The free cloud tier can be slow on first load and sleeps after inactivity.
- The upload limit is 20 MB (set in `.streamlit/config.toml`).

## About the optional pretrained model
`requirements.txt` stays lightweight and does not include PyTorch, so the deployed app uses the rule-based naming and shows a message if you pick the pretrained model. To enable it online, add `torch` and `torchvision` to `requirements.txt` (the build becomes much larger and slower and may exceed free-tier limits). Running it locally with `requirements-ml.txt` is the safer choice.

Note: `freshness_head.pt` (created by `train_freshness.py`) is not in this package. Train it locally first, then add the file next to `app.py` if you ever want the freshness model online.

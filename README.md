# Satellite change detection website (backend + frontend)

Folder (everything together in change_app/):
  server.py, requirements.txt, infer.py, model.py, intensity.py, train_mean_std.npz, static/index.html
  best_model.pth   <- included (your trained model, same training run as train_mean_std.npz)

Run (Windows, VS Code terminal):
  python -m venv venv
  venv\Scripts\activate
  pip install -r requirements.txt
  python server.py
Open http://127.0.0.1:5000 in Chrome.

Before showing your sir: open static/index.html, search for PROJECT, and fill in your name, guide, abstract and metrics.

Easiest way on Windows: double-click run.bat (it installs, starts the server and opens the website).

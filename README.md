
Phishing Detector - Ready to Run
================================

How to run (Windows):
1. Create and activate virtual env:
   python -m venv venv
   venv\Scripts\activate

2. Install deps:
   pip install -r requirements.txt

3. Run the web app (already includes trained model):
   python app.py
   Open http://127.0.0.1:5000

Notes:
- The project includes a trained model (models/artifacts.pkl) so you don't need to run training.
- You may retrain by running train_model.py if you want to improve/change dataset.

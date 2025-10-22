from flask import Flask, request, render_template, send_file, redirect, url_for, flash
import joblib, os, io, pandas as pd, numpy as np
from utils.features import extract_basic_features
from scipy.sparse import hstack, csr_matrix

app = Flask(__name__)
app.secret_key = 'devkey'

ARTIFACT = 'models/artifacts.pkl'
if not os.path.exists(ARTIFACT):
    raise FileNotFoundError('models/artifacts.pkl not found. Please run train_model.py to create it.')

# Load trained model artifacts
art = joblib.load(ARTIFACT)
tfidf = art['tfidf']
scaler = art['scaler']
model = art['model']


# ---------- Helper Functions ----------
def prepare_text(text):
    """Extracts features and combines them into a single vector for prediction"""
    feats = extract_basic_features(text)
    num = np.array([[feats['n_urls'], feats['n_ip_urls'], feats['urgent_words'],
                     feats['uppercase_ratio'], feats['num_digits'],
                     feats['num_exclamations'], feats['contains_http']]])
    num_scaled = csr_matrix(
        scaler.transform(pd.DataFrame(num, columns=[
            'n_urls', 'n_ip_urls', 'urgent_words', 'uppercase_ratio',
            'num_digits', 'num_exclamations', 'contains_http'
        ]))
    )
    text_vec = tfidf.transform([text])
    X = hstack([text_vec, num_scaled])
    return X, feats


def explain(feats):
    """Provides human-readable explanations for the result"""
    reasons = []
    if feats['n_urls'] > 0:
        reasons.append(f'Contains {feats["n_urls"]} link(s)')
    if feats['n_ip_urls'] > 0:
        reasons.append('Contains IP-address URL')
    if feats['urgent_words'] > 0:
        reasons.append(f'Contains urgent words ({feats["urgent_words"]})')
    if feats['num_exclamations'] > 0:
        reasons.append(f'Has {feats["num_exclamations"]} exclamation(s)')
    if feats['uppercase_ratio'] > 0.3:
        reasons.append('High uppercase ratio (shouting)')
    if not reasons:
        reasons.append('No obvious simple indicators; model used text features')
    return reasons


# ---------- Main Page ----------
@app.route('/', methods=['GET', 'POST'])
def index():
    result = None
    prob = None
    reasons = []

    if request.method == 'POST':
        from_field = request.form.get('from_field', '')
        subject = request.form.get('subject', '')
        body = request.form.get('body', '')
        text = ' '.join([from_field, subject, body])

        X, feats = prepare_text(text)

        # Get probability for both classes
        probs = model.predict_proba(X)[0]
        prob_phish = float(probs[1]) * 100  # phishing %
        prob_legit = float(probs[0]) * 100  # legit %

        # Determine label
        if prob_phish > prob_legit:
            result = 'PHISHING'
            prob = prob_phish
        else:
            result = 'LEGIT'
            prob = prob_legit

        # Fix scaling issue (remove extra *100)
        prob = round(prob, 2)
        reasons = explain(feats)

    return render_template(
        'index.html',
        result=result or "No result",
        prob=(prob if prob is not None else 0),
        reasons=reasons or []
    )


# ---------- CSV Upload Page ----------
@app.route('/upload', methods=['GET', 'POST'])
def upload():
    if request.method == 'POST':
        f = request.files.get('file')
        if not f:
            flash('No file uploaded', 'error')
            return redirect(url_for('upload'))

        df = pd.read_csv(f)
        preds = []
        probs = []

        for t in df['text'].astype(str).tolist():
            X, feats = prepare_text(t)
            prob_phish = float(model.predict_proba(X)[0][1]) * 100
            preds.append(1 if prob_phish > 50 else 0)
            probs.append(round(prob_phish, 2))

        df['Prediction'] = ['PHISHING' if p == 1 else 'LEGIT' for p in preds]
        df['Phishing Probability (%)'] = probs

        out = io.BytesIO()
        df.to_csv(out, index=False)
        out.seek(0)
        return send_file(out, download_name='predictions.csv', as_attachment=True)

    return render_template('upload.html')


# ---------- API Endpoint ----------
@app.route('/api/check', methods=['POST'])
def api_check():
    data = request.get_json(force=True)
    text = data.get('email_text', '')

    X, feats = prepare_text(text)
    prob_phish = float(model.predict_proba(X)[0][1]) * 100
    label = 'PHISHING' if prob_phish > 50 else 'LEGIT'

    return {
        'label': label,
        'probability': round(prob_phish, 2),
        'reasons': explain(feats)
    }


if __name__ == '__main__':
    app.run(debug=True)

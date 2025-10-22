
import pandas as pd, joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from scipy.sparse import hstack, csr_matrix
from utils.features import extract_basic_features

def build_and_train(path='dataset/emails_ready.csv', out='models/artifacts.pkl'):
    df = pd.read_csv(path)
    df = df.dropna(subset=['text','label'])
    df['label'] = df['label'].astype(int)
    tfidf = TfidfVectorizer(stop_words='english', max_features=3000, ngram_range=(1,2))
    X_text = tfidf.fit_transform(df['text'].astype(str))
    feats = df['text'].apply(extract_basic_features).apply(pd.Series)
    scaler = StandardScaler()
    X_num = csr_matrix(scaler.fit_transform(feats))
    X = hstack([X_text, X_num])
    y = df['label']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    clf = RandomForestClassifier(n_estimators=200, class_weight='balanced', random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)
    joblib.dump({'tfidf': tfidf, 'scaler': scaler, 'model': clf}, out)
    print('Saved', out)

if __name__=='__main__':
    build_and_train()

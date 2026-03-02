from flask import Flask, request, redirect, url_for, session
import pandas as pd
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import sqlite3

app = Flask(__name__)
app.secret_key = "hpv_super_secret_key"

DATABASE = "users.db"
MODEL_PATH = "hpv_model.pkl"

# ================= DATABASE =================
def init_db():
    conn = sqlite3.connect(DATABASE)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE,
            password TEXT
        )
    ''')
    conn.commit()
    conn.close()

init_db()

# ================= GENE LIST =================
TOP_GENES = [
    'CXCL8','CXCL10','CCL20','IFIT1','MX1','OAS1','ISG15',
    'RSAD2','IFIT2','IFIT3','BST2','XAF1','CXCL9','CXCL11',
    'IRF7','STAT1','IRF1','GBP1','HLA-F','TAP1','PSMB9',
    'SAMD9','USP18','DDX58','IFIH1','MDA5','CXCL2','CXCR4'
]

# ================= MODEL =================
class VirusDetector:

    def __init__(self):
        self.model = None
        self.scaler = None
        self.used_genes = None
        self.is_trained = False
        self.load_model()

    def load_model(self):
        if os.path.exists(MODEL_PATH):
            data = joblib.load(MODEL_PATH)
            self.model = data["model"]
            self.scaler = data["scaler"]
            self.used_genes = data["genes"]
            self.is_trained = True

    def train_model(self, file):
        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        if "HPV_Status" not in df.columns:
            raise KeyError("HPV_Status column required")

        genes = [g for g in TOP_GENES if g in df.columns]

        if len(genes) < 5:
            raise KeyError("Minimum 5 gene columns required")

        df[genes] = df[genes].apply(pd.to_numeric, errors='coerce')
        df = df.dropna()

        if len(df) < 20:
            raise ValueError("Dataset must contain at least 20 samples")

        X = df[genes]
        y = df["HPV_Status"]

        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=0.2,
            random_state=42,
            stratify=y
        )

        self.scaler = StandardScaler()
        X_train = self.scaler.fit_transform(X_train)
        X_test = self.scaler.transform(X_test)

        self.model = HistGradientBoostingClassifier(
            max_iter=300,
            learning_rate=0.05,
            max_depth=6,
            random_state=42
        )

        self.model.fit(X_train, y_train)

        joblib.dump({
            "model": self.model,
            "scaler": self.scaler,
            "genes": genes
        }, MODEL_PATH)

        self.used_genes = genes
        self.is_trained = True

        if len(set(y_test)) > 1:
            probs = self.model.predict_proba(X_test)[:, 1]
            return round(float(roc_auc_score(y_test, probs)), 4)
        else:
            return "AUC unavailable"

    def predict(self, file):

        if not self.is_trained:
            raise ValueError("Model not trained")

        df = pd.read_csv(file)
        df.columns = df.columns.str.strip()

        df[self.used_genes] = df[self.used_genes].apply(
            pd.to_numeric, errors='coerce'
        )

        df = df.dropna()

        sample = df[self.used_genes].iloc[0].values.reshape(1, -1)
        sample = self.scaler.transform(sample)

        return float(self.model.predict_proba(sample)[0][1])

detector = VirusDetector()

# ================= STYLES =================
STYLE = """
<style>
body {
    margin: 0;
    font-family: 'Segoe UI', sans-serif;
    background: url('https://images.unsplash.com/photo-1581091012184-7c2c9d1b0b47') no-repeat center center fixed;
    background-size: cover;
}
.container {
    width: 400px;
    margin: 100px auto;
    background: rgba(255,255,255,0.95);
    padding: 30px;
    border-radius: 15px;
    box-shadow: 0 8px 32px rgba(0,0,0,0.3);
}
h2 {
    text-align: center;
    color: #0d6efd;
}
input, button {
    width: 100%;
    padding: 10px;
    margin-top: 10px;
    border-radius: 8px;
    border: 1px solid #ccc;
}
button {
    background: linear-gradient(45deg,#0d6efd,#20c997);
    color: white;
    font-weight: bold;
    border: none;
}
button:hover {
    opacity: 0.9;
}
.dashboard {
    margin: 50px;
    background: rgba(255,255,255,0.95);
    padding: 30px;
    border-radius: 20px;
}
.card {
    padding: 20px;
    background: linear-gradient(45deg,#0d6efd,#6610f2);
    color: white;
    border-radius: 15px;
    margin-bottom: 20px;
}
</style>
"""

# ================= ROUTES =================

@app.route('/')
def home():
    return STYLE + """
    <div class="container">
        <h2>🦠 HPV16 Detection System</h2>
        <a href='/login'><button>Login</button></a>
        <a href='/register'><button>Register</button></a>
    </div>
    """

@app.route('/register', methods=['GET','POST'])
def register():

    if request.method == 'POST':
        try:
            conn = sqlite3.connect(DATABASE)
            c = conn.cursor()
            c.execute(
                "INSERT INTO users (username,password) VALUES (?,?)",
                (request.form['username'], request.form['password'])
            )
            conn.commit()
            conn.close()
            return redirect(url_for('login'))
        except:
            return "Username exists"

    return STYLE + """
    <div class="container">
        <h2>📝 Register</h2>
        <form method='post'>
            <input type='text' name='username' placeholder='Username' required>
            <input type='password' name='password' placeholder='Password' required>
            <button type='submit'>Register</button>
        </form>
    </div>
    """

@app.route('/login', methods=['GET','POST'])
def login():

    if request.method == 'POST':
        conn = sqlite3.connect(DATABASE)
        c = conn.cursor()
        c.execute(
            "SELECT * FROM users WHERE username=? AND password=?",
            (request.form['username'], request.form['password'])
        )
        user = c.fetchone()
        conn.close()

        if user:
            session['user'] = request.form['username']
            return redirect(url_for('dashboard'))
        else:
            return "Invalid login"

    return STYLE + """
    <div class="container">
        <h2>🔐 Professional Login</h2>
        <form method='post'>
            <input type='text' name='username' placeholder='Username' required>
            <input type='password' name='password' placeholder='Password' required>
            <button type='submit'>Login</button>
        </form>
    </div>
    """

@app.route('/dashboard')
def dashboard():

    if 'user' not in session:
        return redirect(url_for('login'))

    return STYLE + f"""
    <div class="dashboard">
        <h2>Welcome Dr. {session['user']} 👋</h2>

        <div class="card">
            <h3>🧬 Train HPV Detection Model</h3>
            <form action='/train' method='post' enctype='multipart/form-data'>
                <input type='file' name='file' required>
                <button type='submit'>Train Model</button>
            </form>
        </div>

        <div class="card">
            <h3>🧪 Predict Patient Status</h3>
            <form action='/predict' method='post' enctype='multipart/form-data'>
                <input type='file' name='file' required>
                <button type='submit'>Predict</button>
            </form>
        </div>

        <a href='/logout'>
            <button style='background:red;'>Logout</button>
        </a>
    </div>
    """

@app.route('/train', methods=['POST'])
def train():

    auc = detector.train_model(request.files['file'])

    return STYLE + f"""
    <div class='container'>
        <h2>Model Trained ✅</h2>
        <h3>AUC: {auc}</h3>
        <a href='/dashboard'><button>Back</button></a>
    </div>
    """

@app.route('/predict', methods=['POST'])
def predict():

    prob = detector.predict(request.files['file'])

    status = "HPV16 Positive" if prob > 0.5 else "HPV16 Negative"
    color = "red" if prob > 0.5 else "green"

    return STYLE + f"""
    <div class="container">
        <h2>Prediction Result</h2>
        <h3 style='color:{color}'>{status}</h3>
        <h4>Confidence: {round(prob*100,2)}%</h4>
        <a href='/dashboard'><button>Back</button></a>
    </div>
    """

@app.route('/logout')
def logout():
    session.pop('user', None)
    return redirect(url_for('home'))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
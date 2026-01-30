import os
import io
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from flask import Flask, render_template, request, send_from_directory, redirect, url_for
from lime.lime_tabular import LimeTabularExplainer
import shap
import sqlite3
import re



# ---------------------------
# Config
# ---------------------------
MODEL_PATH = "Models/voting_model.sav"
SCALER_PATH = "Models/scaler.sav"
PLOTS_DIR = "static/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

# Selected features order used in training
selected_features = [
    'Age', 'BMI', 'Tumor_Size', 'Cycles_Completed', 'Nausea_Severity',
    'Genetic_Mutation', 'Tumor_Stage', 'Metastasis_Status',
    'Chemotherapy_Regimen', 'Tumor_Response'
]

# ---------------------------
# Flask init + load model
# ---------------------------
app = Flask(__name__)
scaler = joblib.load(SCALER_PATH)
voting_model = joblib.load(MODEL_PATH)

# We'll need a background dataset for LIME and SHAP. Ideally use a sample of training data.
# If you have saved training data, load it. Otherwise create a tiny "default" background.
# Try to load a CSV named "Dataset/perfect_r2_chemotherapy_dataset.csv" if present (optional).
bg_X = None
if os.path.exists("Dataset/perfect_r2_chemotherapy_dataset.csv"):
    df_bg = pd.read_csv("Dataset/perfect_r2_chemotherapy_dataset.csv")
    # Ensure same selected_features exist
    try:
        bg = df_bg[selected_features].copy()
        # If categorical encoded? we'll assume they are encoded already in CSV; otherwise convert to numeric
        bg_X = bg.values.astype(float)
    except Exception:
        bg_X = None

# Fallback random background (small)
if bg_X is None:
    rng = np.random.RandomState(42)
    bg_X = rng.normal(size=(100, len(selected_features)))

# Create LIME explainer (tabular)
lime_explainer = LimeTabularExplainer(
    training_data=bg_X,
    mode="regression",
    feature_names=selected_features,
    discretize_continuous=True,
)

# Create SHAP explainer using model and background
# shap.Explainer will choose a reasonable algorithm; pass a small background to speed up.
try:
    shap_explainer = shap.Explainer(voting_model.predict, bg_X)
except Exception:
    shap_explainer = None


# ---------------------------
# Helpers: plotting LIME + SHAP
# ---------------------------

def make_lime_plot(input_arr_scaled, input_arr_raw, idx=0):
    """
    input_arr_scaled: scaled numpy (1, n_features) used by model
    input_arr_raw: unscaled values (1, n_features) — used by LIME to show meaningful values
    returns path to saved PNG
    """
    # For LIME we want to explain using raw feature values — but the model expects scaled inputs.
    # So, provide a prediction function that will scale given raw input and call model.predict.
    def predict_fn(raw_array):
        # raw_array shape (m, n_features)
        scaled = scaler.transform(raw_array)
        return voting_model.predict(scaled)

    exp = lime_explainer.explain_instance(
        data_row=input_arr_raw.ravel(),
        predict_fn=predict_fn,
        num_features=len(selected_features)
    )

    # Convert explanation to list and plot bar chart of weights
    exp_list = exp.as_list(label=0)
    # exp_list is list of (feature_desc, weight)
    feat_names = [f[0] for f in exp_list]
    weights = np.array([f[1] for f in exp_list])

    # Plot
    fig, ax = plt.subplots(figsize=(14, 10))
    y_pos = np.arange(len(feat_names))
    ax.barh(y_pos, weights[::-1], align='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(feat_names[::-1], fontsize=12)
    ax.set_xlabel("LIME Weight (positive -> increases prediction)", fontsize=14)
    ax.set_title("LIME Explanation (feature contributions)", fontsize=16, fontweight='bold')
    plt.tight_layout()

    fname = f"lime_{int(time.time()*1000)}.png"
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return fname


def make_shap_bar(input_arr_scaled, input_arr_raw, idx=0):
    """
    Compute SHAP values for a single instance and produce a bar plot of absolute mean SHAP values.
    """
    # If explainer not available, return None
    if shap_explainer is None:
        return None

    # shap_explainer expects raw-like inputs compatible with the masker used; our explainer was created with bg_X
    # If the explainer expects scaled inputs, ensure to pass accordingly. We'll try passing scaled inputs first;
    # if values look off, fall back to passing raw values.
    try:
        shap_vals = shap_explainer(input_arr_scaled)
    except Exception:
        try:
            shap_vals = shap_explainer(input_arr_raw)
        except Exception:
            return None

    # shap_vals is an Explanation object. For a single sample shap_vals.values shape is (1, n_features)
    try:
        sv = np.abs(shap_vals.values).mean(axis=0)  # mean(|shap|) across samples (here single sample)
    except Exception:
        # fallback: if shap_vals is a list-like
        sv = np.abs(np.array(shap_vals)).mean(axis=0)

    # Bar plot of absolute shap values
    fig, ax = plt.subplots(figsize=(14, 10))
    y_pos = np.arange(len(selected_features))
    ax.barh(y_pos, sv[::-1], align='center')
    ax.set_yticks(y_pos)
    ax.set_yticklabels(selected_features[::-1], fontsize=12)
    ax.set_xlabel("|SHAP value| (feature importance)", fontsize=14)
    ax.set_title("SHAP Feature Importance (absolute values)", fontsize=16, fontweight='bold')
    plt.tight_layout()

    fname = f"shap_{int(time.time()*1000)}.png"
    path = os.path.join(PLOTS_DIR, fname)
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return fname

def classify_dosage_level(value):
    if value < 200:
        return "Low"
    elif value < 400:
        return "Moderate"
    else:
        return "High"

# ---------------------------
# Routes
# ---------------------------


@app.route("/predict", methods=["POST"])
def predict():
    try:
        # Read features from form; expect numeric encoded inputs
        values = []
        for feat in selected_features:
            val = request.form.get(feat)
            if val is None:
                # default to 0 if missing
                val = 0.0
            values.append(float(val))
        input_raw = np.array(values).reshape(1, -1)  # raw/unscaled
        input_scaled = scaler.transform(input_raw)  # scaled for model

        # Model prediction
        # pred = float(voting_model.predict(input_scaled)[0])
        pred = float(voting_model.predict(input_scaled)[0])
        dosage_level = classify_dosage_level(pred)

        # Generate explanation plots
        lime_img = make_lime_plot(input_scaled, input_raw)
        shap_img = make_shap_bar(input_scaled, input_raw)

        # Cleanup old images older than 1 hour to avoid folder bloat (optional)
        try:
            now_ts = time.time()
            for f in os.listdir(PLOTS_DIR):
                p = os.path.join(PLOTS_DIR, f)
                if os.path.isfile(p) and now_ts - os.path.getmtime(p) > 3600:
                    os.remove(p)
        except Exception:
            pass

        return render_template(
            "result.html",
            prediction_text=f"{pred:.2f} mg/m²",
            dosage_level=dosage_level,
            lime_img=lime_img,
            shap_img=shap_img,
            input_values={k: v for k, v in zip(selected_features, values)}
        )

    except Exception as e:
        return render_template("home.html", prediction_text=f"Error: {str(e)}")


# Serve plot images (Flask static already serves static/, but exposing route helps)
@app.route("/plots/<path:filename>")
def plots(filename):
    return send_from_directory(PLOTS_DIR, filename)


@app.route("/signup", methods=["GET", "POST"])
def signup():
    if request.method == "GET":
        return render_template("signup.html")
    else:
        username = request.form.get('user','')
        name = request.form.get('name','')
        email = request.form.get('email','')
        number = request.form.get('mobile','')
        password = request.form.get('password','')

        # Server-side validation
        username_pattern = r'^.{6,}$'
        name_pattern = r'^[A-Za-z ]{3,}$'
        email_pattern = r'^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$'
        mobile_pattern = r'^[6-9][0-9]{9}$'
        password_pattern = r'^(?=.*\d)(?=.*[a-z])(?=.*[A-Z]).{8,}$'

        if not re.match(username_pattern, username):
            return render_template("signup.html", message="Username must be at least 6 characters.")
        if not re.match(name_pattern, name):
            return render_template("signup.html", message="Full Name must be at least 3 letters, only letters and spaces allowed.")
        if not re.match(email_pattern, email):
            return render_template("signup.html", message="Enter a valid email address.")
        if not re.match(mobile_pattern, number):
            return render_template("signup.html", message="Mobile must start with 6-9 and be 10 digits.")
        if not re.match(password_pattern, password):
            return render_template("signup.html", message="Password must be at least 8 characters, with an uppercase letter, a number, and a lowercase letter.")

        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("SELECT 1 FROM info WHERE user = ?", (username,))
        if cur.fetchone():
            con.close()
            return render_template("signup.html", message="Username already exists. Please choose another.")
        
        cur.execute("insert into `info` (`user`,`name`, `email`,`mobile`,`password`) VALUES (?, ?, ?, ?, ?)",(username,name,email,number,password))
        con.commit()
        con.close()
        return redirect(url_for('login'))

@app.route("/signin", methods=["GET", "POST"])
def signin():
    if request.method == "GET":
        return render_template("signin.html")
    else:
        mail1 = request.form.get('user','')
        password1 = request.form.get('password','')
        con = sqlite3.connect('signup.db')
        cur = con.cursor()
        cur.execute("select `user`, `password` from info where `user` = ? AND `password` = ?",(mail1,password1,))
        data = cur.fetchone()

        if data == None:
            return render_template("signin.html", message="Invalid username or password.")    

        elif mail1 == 'admin' and password1 == 'admin':
            return render_template("home.html")

        elif mail1 == str(data[0]) and password1 == str(data[1]):
            return render_template("home.html")
        else:
            return render_template("signin.html", message="Invalid username or password.")

@app.route('/')
def index():
	return render_template('index.html')

@app.route("/home", methods=["GET"])
def home():
    return render_template("home.html", prediction_text=None)

@app.route('/graphs')
def graphs():
	return render_template('graphs.html')

@app.route('/logon')
def logon():
	return render_template('signup.html')

@app.route('/login')
def login():
	return render_template('signin.html')


if __name__ == "__main__":
    # when running locally, use debug=False in production
    app.run(debug=True)


import os
import math
import pickle
import pandas as pd

from pathlib import Path
from flask import Flask, request, render_template_string

app = Flask(__name__)

BASE_DIR = Path(__file__).resolve().parent

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

with open(BASE_DIR / "perceptron.pkl", "rb") as file:
    model = pickle.load(file)

# Confirm these labels with your training dataset.
CATEGORY_MAP = {
    0: "Not Placed",
    1: "Placed"
}

# ==========================================
# HTML, CSS AND JAVASCRIPT
# ==========================================

HTML = """
<!DOCTYPE html>
<html lang="en">

<head>

<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">

<title>PlacementAI | Student Placement Predictor</title>

<style>

* {
    margin: 0;
    padding: 0;
    box-sizing: border-box;
}

:root {
    --background: #080d1c;
    --card: #111b30;
    --primary: #6366f1;
    --secondary: #8b5cf6;
    --cyan: #22d3ee;
    --text: #f8fafc;
    --muted: #94a3b8;
    --border: #28354c;
    --success: #22c55e;
    --danger: #f43f5e;
}

body {
    font-family: "Segoe UI", Arial, sans-serif;
    min-height: 100vh;
    background: var(--background);
    color: var(--text);
    display: flex;
    flex-direction: column;
    overflow-x: hidden;
}

/* ==========================================
   ANIMATED BACKGROUND
========================================== */

.background {
    position: fixed;
    inset: 0;
    z-index: -1;
    overflow: hidden;
    pointer-events: none;
}

.orb {
    position: absolute;
    width: 380px;
    height: 380px;
    border-radius: 50%;
    filter: blur(110px);
    opacity: 0.23;
    animation: floatOrb 12s ease-in-out infinite;
}

.orb-one {
    top: -100px;
    left: -100px;
    background: #6366f1;
}

.orb-two {
    bottom: -120px;
    right: -80px;
    background: #9333ea;
    animation-delay: -4s;
}

.orb-three {
    top: 40%;
    left: 48%;
    background: #0891b2;
    animation-delay: -7s;
}

@keyframes floatOrb {
    0%, 100% {
        transform: translate(0, 0);
    }
    50% {
        transform: translate(60px, -45px);
    }
}

/* ==========================================
   NAVIGATION
========================================== */

.navbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 19px 7%;
    border-bottom: 1px solid var(--border);
    background: rgba(8, 13, 28, 0.75);
    backdrop-filter: blur(15px);
}

.brand {
    display: flex;
    align-items: center;
    gap: 12px;
    font-size: 24px;
    font-weight: 800;
}

.logo {
    width: 45px;
    height: 45px;
    display: grid;
    place-items: center;
    background: linear-gradient(135deg,
        var(--primary), var(--secondary));
    border-radius: 14px;
    font-size: 24px;
    box-shadow: 0 0 25px rgba(99,102,241,0.3);
}

.brand span {
    color: #a5b4fc;
}

.online {
    display: flex;
    align-items: center;
    gap: 9px;
    padding: 9px 16px;
    border: 1px solid rgba(34,197,94,0.25);
    border-radius: 30px;
    background: rgba(34,197,94,0.08);
    color: #86efac;
    font-size: 12px;
}

.online-dot {
    height: 8px;
    width: 8px;
    border-radius: 50%;
    background: var(--success);
    animation: pulse 2s infinite;
}

@keyframes pulse {
    0%, 100% {
        box-shadow: 0 0 0 0 rgba(34,197,94,0.4);
    }

    50% {
        box-shadow: 0 0 0 7px rgba(34,197,94,0);
    }
}

/* ==========================================
   MAIN AND HERO
========================================== */

main {
    flex: 1;
    max-width: 1200px;
    width: 100%;
    margin: auto;
    padding: 55px 25px;
}

.hero {
    text-align: center;
    margin-bottom: 45px;
    animation: fadeUp 0.8s ease both;
}

.badge {
    display: inline-block;
    border: 1px solid rgba(139,92,246,0.4);
    background: rgba(139,92,246,0.1);
    color: #c4b5fd;
    font-size: 12px;
    font-weight: 600;
    letter-spacing: 1.6px;
    border-radius: 30px;
    padding: 9px 18px;
    margin-bottom: 23px;
}

.hero h1 {
    font-size: clamp(32px, 5vw, 58px);
    font-weight: 800;
    line-height: 1.2;
    margin-bottom: 18px;
}

.gradient-text {
    background: linear-gradient(
        90deg, #818cf8, #c084fc, #22d3ee, #818cf8
    );
    background-size: 300%;
    background-clip: text;
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    animation: gradientMove 6s linear infinite;
}

@keyframes gradientMove {
    from {
        background-position: 0%;
    }
    to {
        background-position: 300%;
    }
}

.hero p {
    max-width: 670px;
    margin: auto;
    color: var(--muted);
    font-size: 16px;
    line-height: 1.8;
}

@keyframes fadeUp {
    from {
        opacity: 0;
        transform: translateY(25px);
    }
    to {
        opacity: 1;
        transform: translateY(0);
    }
}

/* ==========================================
   INFORMATION CARDS
========================================== */

.info-grid {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 18px;
    margin-bottom: 25px;
}

.info-card {
    display: flex;
    align-items: center;
    gap: 15px;
    padding: 20px;
    border: 1px solid var(--border);
    border-radius: 17px;
    background: rgba(17,27,48,0.8);
    transition: 0.3s ease;
    animation: fadeUp 0.8s ease both;
}

.info-card:nth-child(2) {
    animation-delay: 0.15s;
}

.info-card:nth-child(3) {
    animation-delay: 0.3s;
}

.info-card:hover {
    transform: translateY(-5px);
    border-color: var(--primary);
    box-shadow: 0 10px 30px rgba(99,102,241,0.15);
}

.info-icon {
    display: grid;
    place-items: center;
    flex-shrink: 0;
    width: 48px;
    height: 48px;
    background: rgba(99,102,241,0.13);
    border-radius: 13px;
    font-size: 24px;
}

.info-card h3 {
    font-size: 15px;
    margin-bottom: 6px;
}

.info-card p {
    font-size: 12px;
    color: var(--muted);
}

/* ==========================================
   PREDICTION DASHBOARD
========================================== */

.dashboard {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 25px;
    align-items: stretch;
}

.card {
    background: rgba(17,27,48,0.82);
    backdrop-filter: blur(18px);
    border: 1px solid var(--border);
    border-radius: 24px;
    padding: 30px;
    box-shadow: 0 20px 50px rgba(0,0,0,0.22);
    animation: fadeUp 0.9s ease both;
}

.card-title {
    display: flex;
    align-items: center;
    gap: 12px;
    margin-bottom: 12px;
}

.card-title h2 {
    font-size: 23px;
}

.description {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    margin-bottom: 28px;
}

/* ==========================================
   INPUT FORM
========================================== */

.form-group {
    margin-bottom: 25px;
}

.form-group label {
    display: block;
    font-size: 14px;
    font-weight: 600;
    margin-bottom: 12px;
}

.input-wrapper {
    position: relative;
}

.input-wrapper input {
    width: 100%;
    padding: 17px 65px 17px 18px;
    font-family: inherit;
    font-size: 17px;
    color: white;
    background: #0b1222;
    border: 1px solid #334155;
    outline: none;
    border-radius: 13px;
    transition: 0.25s;
}

.input-wrapper input:focus {
    border-color: var(--primary);
    box-shadow: 0 0 0 4px rgba(99,102,241,0.13);
}

.input-wrapper input::placeholder {
    color: #64748b;
}

.input-unit {
    position: absolute;
    right: 17px;
    top: 50%;
    transform: translateY(-50%);
    color: var(--muted);
    font-size: 12px;
    pointer-events: none;
}

.help-text {
    color: var(--muted);
    font-size: 12px;
    margin-top: 9px;
    line-height: 1.6;
}

.slider {
    appearance: none;
    width: 100%;
    height: 7px;
    border-radius: 10px;
    background: #334155;
    margin-top: 20px;
    cursor: pointer;
    accent-color: var(--primary);
}

.slider::-webkit-slider-thumb {
    appearance: none;
    width: 20px;
    height: 20px;
    border: 3px solid #c7d2fe;
    background: var(--primary);
    border-radius: 50%;
    box-shadow: 0 0 15px rgba(99,102,241,0.6);
}

.slider::-moz-range-thumb {
    width: 15px;
    height: 15px;
    border: 3px solid #c7d2fe;
    background: var(--primary);
    border-radius: 50%;
}

.slider-labels {
    display: flex;
    justify-content: space-between;
    color: var(--muted);
    font-size: 11px;
    margin-top: 10px;
}

/* ==========================================
   BUTTONS
========================================== */

.predict-btn {
    position: relative;
    width: 100%;
    border: none;
    border-radius: 13px;
    padding: 17px;
    font-size: 16px;
    font-weight: 700;
    color: white;
    cursor: pointer;
    background: linear-gradient(135deg,
        var(--primary), var(--secondary));
    overflow: hidden;
    transition: 0.3s;
}

.predict-btn::before {
    content: "";
    position: absolute;
    width: 50%;
    height: 100%;
    left: -80%;
    top: 0;
    background: rgba(255,255,255,0.15);
    transform: skewX(-20deg);
    animation: shine 4s infinite;
}

@keyframes shine {
    0%, 55% {
        left: -80%;
    }
    100% {
        left: 150%;
    }
}

.predict-btn:hover {
    transform: translateY(-3px);
    box-shadow: 0 10px 30px rgba(99,102,241,0.4);
}

.predict-btn:disabled {
    opacity: 0.7;
    cursor: wait;
}

.reset-btn {
    display: block;
    text-align: center;
    text-decoration: none;
    margin-top: 13px;
    padding: 12px;
    border: 1px solid var(--border);
    border-radius: 12px;
    color: #cbd5e1;
    font-size: 13px;
    transition: 0.3s;
}

.reset-btn:hover {
    border-color: var(--primary);
    background: rgba(99,102,241,0.09);
}

/* ==========================================
   RESULT SECTION
========================================== */

.result-card {
    display: flex;
    flex-direction: column;
}

.empty-state {
    flex: 1;
    min-height: 340px;
    display: flex;
    flex-direction: column;
    justify-content: center;
    align-items: center;
    text-align: center;
}

.empty-icon {
    display: grid;
    place-items: center;
    width: 120px;
    height: 120px;
    border: 1px solid rgba(99,102,241,0.35);
    border-radius: 50%;
    background: rgba(99,102,241,0.08);
    font-size: 50px;
    margin-bottom: 25px;
    animation: floating 3s ease-in-out infinite;
}

@keyframes floating {
    0%, 100% {
        transform: translateY(0);
    }
    50% {
        transform: translateY(-10px);
    }
}

.empty-state h3 {
    font-size: 21px;
    margin-bottom: 12px;
}

.empty-state p {
    color: var(--muted);
    font-size: 14px;
    line-height: 1.7;
    max-width: 300px;
}

.result-box {
    padding: 27px 18px;
    border-radius: 18px;
    text-align: center;
    animation: resultAppear 0.65s ease both;
}

@keyframes resultAppear {
    from {
        opacity: 0;
        transform: scale(0.85);
    }
    to {
        opacity: 1;
        transform: scale(1);
    }
}

.result-box.success {
    background: rgba(34,197,94,0.08);
    border: 1px solid rgba(34,197,94,0.35);
    color: #4ade80;
}

.result-box.danger {
    background: rgba(244,63,94,0.08);
    border: 1px solid rgba(244,63,94,0.35);
    color: #fb7185;
}

.result-icon {
    display: grid;
    place-items: center;
    width: 88px;
    height: 88px;
    margin: 0 auto 20px;
    border-radius: 50%;
    border: 2px solid currentColor;
    font-size: 44px;
    animation: resultGlow 2.5s infinite;
}

@keyframes resultGlow {
    0%, 100% {
        box-shadow: 0 0 10px currentColor;
    }
    50% {
        box-shadow: 0 0 25px currentColor;
    }
}

.result-label {
    font-size: 12px;
    letter-spacing: 2px;
    font-weight: 600;
    margin-bottom: 9px;
}

.result-box h2 {
    font-size: 34px;
    text-transform: uppercase;
    letter-spacing: 1px;
    margin-bottom: 12px;
}

.result-box p {
    font-size: 13px;
    line-height: 1.7;
}

.summary-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 14px;
    margin-top: 22px;
}

.summary-item {
    background: #0b1222;
    border: 1px solid var(--border);
    border-radius: 13px;
    padding: 18px 12px;
    text-align: center;
}

.summary-item p {
    color: var(--muted);
    font-size: 12px;
    margin-bottom: 8px;
}

.summary-item strong {
    font-size: 27px;
    color: #a5b4fc;
}

.recommendation {
    border-left: 3px solid var(--primary);
    border-radius: 7px;
    background: rgba(99,102,241,0.08);
    padding: 17px;
    margin-top: 22px;
}

.recommendation h3 {
    font-size: 14px;
    margin-bottom: 9px;
    color: #c7d2fe;
}

.recommendation p {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.7;
}

.error {
    color: #fda4af;
    background: rgba(244,63,94,0.1);
    border: 1px solid rgba(244,63,94,0.25);
    border-radius: 12px;
    padding: 13px;
    font-size: 13px;
    margin-bottom: 20px;
}

/* ==========================================
   HOW IT WORKS
========================================== */

.how-it-works {
    margin-top: 45px;
    text-align: center;
}

.how-it-works h2 {
    font-size: 25px;
    margin-bottom: 28px;
}

.steps {
    display: grid;
    grid-template-columns: repeat(3, 1fr);
    gap: 19px;
}

.step {
    background: rgba(17,27,48,0.8);
    border: 1px solid var(--border);
    border-radius: 17px;
    padding: 26px 20px;
    transition: 0.3s;
}

.step:hover {
    transform: translateY(-5px);
    border-color: var(--primary);
}

.step-number {
    display: grid;
    place-items: center;
    height: 42px;
    width: 42px;
    background: rgba(99,102,241,0.13);
    color: #a5b4fc;
    font-weight: 800;
    border-radius: 13px;
    margin: 0 auto 17px;
}

.step h3 {
    font-size: 16px;
    margin-bottom: 10px;
}

.step p {
    color: var(--muted);
    font-size: 13px;
    line-height: 1.7;
}

footer {
    border-top: 1px solid var(--border);
    padding: 25px 18px;
    text-align: center;
    color: var(--muted);
    font-size: 12px;
    line-height: 1.9;
}

footer strong {
    color: #a5b4fc;
}

/* ==========================================
   RESPONSIVE DESIGN
========================================== */

@media (max-width: 850px) {

    .dashboard {
        grid-template-columns: 1fr;
    }

    .info-grid,
    .steps {
        grid-template-columns: 1fr;
    }

    main {
        padding: 35px 20px;
    }

    .empty-state {
        min-height: 250px;
    }

}

@media (max-width: 480px) {

    .navbar {
        padding: 15px;
    }

    .brand {
        font-size: 19px;
        gap: 8px;
    }

    .logo {
        width: 37px;
        height: 37px;
        font-size: 19px;
    }

    .online {
        font-size: 10px;
        padding: 8px 10px;
    }

    .card {
        padding: 21px;
    }

    .card-title h2 {
        font-size: 19px;
    }

    .result-box h2 {
        font-size: 27px;
    }

}

@media (prefers-reduced-motion: reduce) {
    *, *::before, *::after {
        animation: none !important;
        transition: none !important;
    }
}

</style>

</head>

<body>

<div class="background">
    <div class="orb orb-one"></div>
    <div class="orb orb-two"></div>
    <div class="orb orb-three"></div>
</div>

<nav class="navbar">

    <div class="brand">
        <div class="logo">🎓</div>
        <div>Placement<span>AI</span></div>
    </div>

    <div class="online">
        <span class="online-dot"></span>
        Model Online
    </div>

</nav>

<main>

    <section class="hero">

        <div class="badge">
            MACHINE LEARNING · CAREER ANALYTICS
        </div>

        <h1>
            Your Career Journey<br>
            <span class="gradient-text">
                Starts Here.
            </span>
        </h1>

        <p>
            Discover your predicted placement category using
            machine learning. Enter your academic CGPA and
            resume score to receive an instant assessment.
        </p>

    </section>

    <section class="info-grid">

        <div class="info-card">
            <div class="info-icon">🧠</div>
            <div>
                <h3>Machine Learning</h3>
                <p>Perceptron classification model</p>
            </div>
        </div>

        <div class="info-card">
            <div class="info-icon">⚡</div>
            <div>
                <h3>Instant Predictions</h3>
                <p>Real-time classification</p>
            </div>
        </div>

        <div class="info-card">
            <div class="info-icon">🎯</div>
            <div>
                <h3>Career Insights</h3>
                <p>Category-based assessment</p>
            </div>
        </div>

    </section>

    <section class="dashboard">

        <!-- INPUT CARD -->

        <div class="card">

            <div class="card-title">
                <div class="info-icon">📝</div>
                <h2>Student Information</h2>
            </div>

            <p class="description">
                Enter your academic and resume details
                to generate a placement prediction.
            </p>

            {% if error %}

                <div class="error">
                    {{ error }}
                </div>

            {% endif %}

            <form method="POST" id="predictionForm">

                <div class="form-group">

                    <label for="cgpa">
                        Academic CGPA
                    </label>

                    <div class="input-wrapper">

                        <input
                            type="number"
                            id="cgpa"
                            name="cgpa"
                            min="0"
                            max="10"
                            step="0.01"
                            placeholder="e.g. 8.5"
                            value="{{ cgpa }}"
                            required
                        >

                        <span class="input-unit">
                            / 10
                        </span>

                    </div>

                    <input
                        type="range"
                        class="slider"
                        id="cgpaSlider"
                        min="0"
                        max="10"
                        step="0.1"
                        value="{{ cgpa if cgpa != '' else 7.5 }}"
                    >

                    <div class="slider-labels">
                        <span>0.0</span>
                        <span>5.0</span>
                        <span>10.0</span>
                    </div>

                    <p class="help-text">
                        Enter your cumulative grade point average.
                    </p>

                </div>

                <div class="form-group">

                    <label for="resume_score">
                        Resume Score
                    </label>

                    <div class="input-wrapper">

                        <input
                            type="number"
                            name="resume_score"
                            id="resume_score"
                            min="0"
                            step="0.01"
                            placeholder="e.g. 8"
                            value="{{ resume_score }}"
                            required
                        >

                        <span class="input-unit">
                            Score
                        </span>

                    </div>

                    <p class="help-text">
                        Enter the resume score using the same
                        scale as the model's training dataset.
                    </p>

                </div>

                <button
                    type="submit"
                    class="predict-btn"
                    id="predictButton"
                >
                    ✦ Predict Placement
                </button>

                <a href="/" class="reset-btn">
                    ↻ Reset Prediction
                </a>

            </form>

        </div>

        <!-- RESULT CARD -->

        <div class="card result-card">

            <div class="card-title">
                <div class="info-icon">📊</div>
                <h2>Prediction Results</h2>
            </div>

            <p class="description">
                Your predicted placement category.
            </p>

            {% if result is not none %}

                <div class="result-box {{ result_class }}">

                    <div class="result-icon">

                        {% if prediction == 1 %}
                            ✓
                        {% else %}
                            !
                        {% endif %}

                    </div>

                    <div class="result-label">
                        PREDICTED CATEGORY
                    </div>

                    <h2>{{ result }}</h2>

                    <p>

                        {% if prediction == 1 %}

                            The model classified your profile
                            into the placement-positive category.

                        {% else %}

                            The model classified your profile
                            into the placement-negative category.

                        {% endif %}

                    </p>

                </div>

                <div class="summary-grid">

                    <div class="summary-item">

                        <p>Academic CGPA</p>

                        <strong>{{ cgpa }}</strong>

                    </div>

                    <div class="summary-item">

                        <p>Resume Score</p>

                        <strong>{{ resume_score }}</strong>

                    </div>

                </div>

                <div class="recommendation">

                    <h3>💡 Career Recommendation</h3>

                    {% if prediction == 1 %}

                        <p>
                            Continue improving your technical
                            skills, projects, communication and
                            interview preparation.
                        </p>

                    {% else %}

                        <p>
                            Focus on strengthening your academic
                            performance, resume, practical projects
                            and interview preparation.
                        </p>

                    {% endif %}

                </div>

                <p class="help-text">
                    Model output class: {{ prediction }}.
                    This prediction is an estimate, not an
                    actual employment decision.
                </p>

            {% else %}

                <div class="empty-state">

                    <div class="empty-icon">
                        🎯
                    </div>

                    <h3>Ready to Predict</h3>

                    <p>
                        Enter your CGPA and resume score,
                        then click Predict Placement to
                        discover your predicted category.
                    </p>

                </div>

            {% endif %}

        </div>

    </section>

    <section class="how-it-works">

        <h2>How It Works</h2>

        <div class="steps">

            <div class="step">
                <div class="step-number">01</div>

                <h3>Enter Your Details</h3>

                <p>
                    Provide your academic CGPA and
                    resume evaluation score.
                </p>
            </div>

            <div class="step">
                <div class="step-number">02</div>

                <h3>AI Classification</h3>

                <p>
                    The trained Perceptron model
                    processes your input features.
                </p>
            </div>

            <div class="step">
                <div class="step-number">03</div>

                <h3>View Your Category</h3>

                <p>
                    Receive your predicted placement
                    category and general career guidance.
                </p>
            </div>

        </div>

    </section>

</main>

<footer>

    <strong>PlacementAI</strong>
    | Intelligent Placement Prediction System

    <br>

    Built with Python, Flask, Scikit-learn
    and Machine Learning.

</footer>

<script>

const cgpaInput = document.getElementById("cgpa");
const cgpaSlider = document.getElementById("cgpaSlider");
const predictionForm = document.getElementById("predictionForm");
const predictButton = document.getElementById("predictButton");

cgpaSlider.addEventListener("input", function() {

    cgpaInput.value = this.value;

});

cgpaInput.addEventListener("input", function() {

    if (this.value !== "") {
        cgpaSlider.value = this.value;
    }

});

predictionForm.addEventListener("submit", function() {

    predictButton.disabled = true;
    predictButton.textContent = "Analyzing Your Profile...";

});

window.addEventListener("pageshow", function() {

    predictButton.disabled = false;
    predictButton.textContent = "✦ Predict Placement";

});

</script>

</body>

</html>
"""


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route("/", methods=["GET", "POST"])
def home():

    result = None
    prediction = None
    result_class = None
    error = None

    cgpa = ""
    resume_score = ""

    if request.method == "POST":

        cgpa = request.form.get("cgpa", "")
        resume_score = request.form.get("resume_score", "")

        try:

            cgpa_value = float(cgpa)
            resume_value = float(resume_score)

            if not math.isfinite(cgpa_value):
                raise ValueError("Please enter a valid CGPA.")

            if not math.isfinite(resume_value):
                raise ValueError("Please enter a valid resume score.")

            if not 0 <= cgpa_value <= 10:
                raise ValueError(
                    "CGPA must be between 0 and 10."
                )

            if resume_value < 0:
                raise ValueError(
                    "Resume score cannot be negative."
                )

            # Use exact feature names from trained model.

            input_data = pd.DataFrame(
                [[cgpa_value, resume_value]],
                columns=["cgpa", "resume_score"]
            )

            # Generate model prediction.

            prediction = int(model.predict(input_data)[0])

            result = CATEGORY_MAP[prediction]

            result_class = (
                "success" if prediction == 1 else "danger"
            )

        except ValueError as exc:

            error = str(exc)
            result = None

        except Exception:

            app.logger.exception("Prediction failed")

            result = None

            error = (
                "Unable to generate prediction. "
                "Please check your input and try again."
            )

    return render_template_string(
        HTML,
        result=result,
        prediction=prediction,
        result_class=result_class,
        cgpa=cgpa,
        resume_score=resume_score,
        error=error
    )


# ==========================================
# HEALTH CHECK ROUTE
# ==========================================

@app.route("/health")
def health():

    return {
        "status": "healthy",
        "model": "Perceptron",
        "features": ["cgpa", "resume_score"]
    }


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    port = int(os.environ.get("PORT", 5000))

    app.run(
        host="0.0.0.0",
        port=port,
        debug=False
    )

from flask import Flask, render_template, request
import os
from datetime import datetime

from agents.vision_agent import analyze_image
from agents.analysis_agent import analyze_predictions
from agents.pdf_generator import generate_pdf

app = Flask(__name__)

# ---------------- CONFIG ----------------
UPLOAD_FOLDER = "static/uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER


# ---------------- LOGIN ----------------
@app.route("/", methods=["GET", "POST"])
def login():
    if request.method == "POST":
        return render_template("dashboard.html")
    return render_template("login.html")


# ---------------- UPLOAD & AI ANALYSIS ----------------
@app.route("/upload", methods=["POST"])
def upload():

    file = request.files.get("image")

    if not file:
        return "<h3 style='color:red'>No file uploaded</h3>"

    # Save image
    path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
    file.save(path)

    # Run Vision Model
    predictions, heatmap, modality, error = analyze_image(path)

    if error:
        return f"<h3 style='color:red'>{error}</h3>"

    # Analyze predictions
    analysis = analyze_predictions(predictions, modality)

    # Build Report Dictionary
    report = {
        "modality": modality.replace("_", " ").title(),
        "region": "Chest / Lungs" if modality == "chest_xray" else "N/A",
        "problem": analysis["problem"],
        "severity": analysis["severity"],
        "confidence": analysis["confidence"],
        "pneumonia_prob": analysis.get("pneumonia_prob", 0),
        "normal_prob": analysis.get("normal_prob", 0),
        "next_steps": "Clinical correlation and specialist review recommended.",
        "treatment": "Management depends on physician evaluation and laboratory findings."
    }

    # Generate PDF
    pdf_path = generate_pdf(report, path, heatmap)

    # Return Report Page (THIS MUST BE INSIDE upload())
    return render_template(
        "report.html",
        image=path,
        heatmap=heatmap,
        report=report,
        pdf_path=pdf_path,
        moment=datetime.now().strftime("%d %B %Y, %H:%M")
    )


# ---------------- DOCTOR APPROVAL ----------------
@app.route("/approve", methods=["POST"])
def approve():
    return f"""
    <h2>Final Doctor-Approved Report</h2>
    <ul>
        <li><b>Imaging Modality:</b> {request.form.get('modality')}</li>
        <li><b>Region:</b> {request.form.get('region')}</li>
        <li><b>Identified Issue:</b> {request.form.get('problem')}</li>
        <li><b>Severity:</b> {request.form.get('severity')}</li>
        <li><b>Confidence:</b> {request.form.get('confidence')}</li>
        <li><b>Next Steps:</b> {request.form.get('next_steps')}</li>
        <li><b>Treatment:</b> {request.form.get('treatment')}</li>
        <li><b>Doctor Notes:</b> {request.form.get('doctor_notes')}</li>
    </ul>
    <p><strong>Status:</strong> Doctor Verified ✅</p>
    """


# ---------------- METRICS PAGE ----------------
@app.route("/metrics")
def metrics():
    return render_template("metrics.html")


# ---------------- RUN ----------------
if __name__ == "__main__":
    app.run(debug=True)

def generate_report_table(analysis, modality):
    if modality == "chest_xray":
        modality_name = "Chest X-ray"
        region = "Chest / Lungs"
        next_steps = "Clinical correlation and pulmonologist review if symptoms persist"
        treatment = "Depends on physician evaluation and laboratory findings"

    else:
        modality_name = "Imaging Study"
        region = "N/A"
        next_steps = "Specialist review recommended"
        treatment = "Depends on clinical evaluation"

    return {
        "modality": modality_name,
        "region": region,
        "problem": analysis["problem"],
        "severity": analysis["severity"],
        "confidence": analysis["confidence"],
        "next_steps": next_steps,
        "treatment": treatment
    }



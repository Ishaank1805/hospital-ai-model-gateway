"""Controlled PHI with exact annotations and clinical false-positive probes."""
import json
from pathlib import Path


def main():
    records = []
    identities = [("Amit Verma", "Sunita Rao", "+91-9876543210"),
                  ("John Smith", "Alice Jones", "212-555-0199"),
                  ("Priya Nair", "Michael Brown", "+44 7700 900123")]
    for index in range(30):
        name, doctor, phone = identities[index % len(identities)]
        mrn, email = f"KMC-{123456 + index}", f"patient{index}@example.com"
        parts = ["Patient: ", (name, "PERSON"), ". MRN: ", (mrn, "MRN"),
                 ". Attending: Dr. ", (doctor, "PERSON"), ". Phone: ", (phone, "PHONE_NUMBER"),
                 ". Email: ", (email, "EMAIL_ADDRESS"),
                 ". No fever. Takes warfarin 0.5 mg daily. BP 120/80 mmHg. Review in 7 days."]
        if index % 2:
            parts += [" Contact ", (name, "PERSON"), " for discharge planning."]
        text, spans = "", []
        for part in parts:
            if isinstance(part, tuple):
                value, kind = part
                spans.append([len(text), len(text) + len(value), kind])
                text += value
            else:
                text += part
        records.append({"patient_id": f"synthetic-{index}", "note": text, "phi_spans": spans,
                        "synthetic_profile": {"patient_name": name, "mrn": mrn, "physician": f"Dr. {doctor}", "phone": phone},
                        "protected_clinical_text": ["No fever", "warfarin 0.5 mg", "120/80 mmHg", "7 days"]})
    for index, text in enumerate([
        "No fever. Takes warfarin 0.5 mg daily. BP 120/80 mmHg. Review in 7 days.",
        "History of Parkinson disease. Negative Murphy sign. No penicillin allergy.",
        "Creatinine 1.42 mg/dL. INR 3.6. Oxygen saturation 98%. No chest pain.",
        "Coats disease treated with dexamethasone. BCVA 20/30. Follow-up in 15 months.",
        "Dose 1000 mg twice daily. Platelets 123456 per microliter. MRN unavailable.",
        "No atrioventricular block. VDD-R pacemaker implanted. Stable at discharge."]):
        records.append({"patient_id": f"negative-{index}", "note": text, "phi_spans": [],
                        "protected_clinical_text": [text]})
    Path("data/privacy_fixtures.jsonl").write_text("".join(json.dumps(row) + "\n" for row in records))
    print(f"Wrote {len(records)} exact synthetic fixtures")


if __name__ == "__main__":
    main()

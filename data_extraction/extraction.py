import fitz  # PyMuPDF
import pandas as pd
import json
import re
import os
from datetime import datetime

def extract_text(pdf_path):
    """"Extract text from a PDF file."""
    doc = fitz.open(pdf_path)
    text = ""

    for page in doc:
        text += page.get_text()

    doc.close()
    return text
def extract_medical_fields(text):
    """Extract specific medical fields from the given text."""
    fields = {}

    patterns = {
        "Name": r"Name\s*:\s*(.*)",
        "Protocol": r"Protocol\s*:\s*(.*)",
        "Birth_date": r"Birth date\s*:\s*(.*)",
        "AMH": r"AMH\s*:\s*([0-9.]+)",
        "AFC": r"AFC\s*:\s*([0-9]+)?",
        "Cycle_number": r"Cycle number\s*:\s*(.*)",
        "Final_response": r"The patient has an (.*?)-response",
        "E2_day5": r"(?:E2[_\s-]*day[_\s-]*5|Estradiol\s*\(Day\s*5\)|E2\s*\(d5\))\s*[:=]?\s*([0-9.]+)"
    }

    for key, pattern in patterns.items():
        match = re.search(pattern, text)

        if match:
            value = match.group(1)
            # Some PDFs match the pattern but group(1) is None or ""
            if value:
                fields[key] = value.strip()
            else:
                fields[key] = None
        else:
            fields[key] = None

    return fields
    
def claculate_age(extracted_fields):
    """Calculate age from birth date string in extracted fields."""
    birth_date_str = extracted_fields.get("Birth_date")  # '27/11/95'
    # Parse the date with the correct format
    birth_date = datetime.strptime(birth_date_str, "%d/%m/%y")  
    # Calculate age
    today = datetime.today()
    age = today.year - birth_date.year - ((today.month, today.day) < (birth_date.month, birth_date.day))
    return age

def append_patient_to_csv(csv_path, extracted_fields):
    """
    Add a new row containing patient data to patients.csv.
    """
    # Convert extracted fields to dataset schema
    cycle_number_raw = extracted_fields.get("Cycle_number")
    cycle_number = int(re.search(r"(\d+)", str(cycle_number_raw)).group(1)) if cycle_number_raw else None
    age=claculate_age(extracted_fields)
    new_row = {
        "patient_id": extracted_fields.get("Name"),
        "cycle_number":cycle_number,
        "Age": age,
        "Protocol": extracted_fields.get("Protocol"),
        "AMH": extracted_fields.get("AMH"),
        "n_Follicles": extracted_fields.get("n_Follicles"),
        "E2_day5": extracted_fields.get("E2_day5"),
        "AFC": extracted_fields.get("AFC"),
        "Patient Response": extracted_fields.get("Final_response")
    }

    # If CSV does not exist → create it
    if not os.path.exists(csv_path):
        print(" CSV not found — creating a new file.")
        df = pd.DataFrame(columns=new_row.keys())
        df.to_csv(csv_path, index=False)
    else:
        
        # Load existing CSV
        df = pd.read_csv(csv_path)
        # Append the new row
        df = pd.concat([df, pd.DataFrame([new_row])], ignore_index=True)

        # Save
        df.to_csv(csv_path, index=False)

        print("✅ New patient added successfully!")
        print(new_row)
if __name__ == "__main__":

    print(" Extracting PDF text...")
    PDF_PATH=r"C:\Users\lanouar\Desktop\assinement_data_science\data\raw\sample.pdf"
    text = extract_text(PDF_PATH)
    print("Extracting medical fields...")
    medical_fields = extract_medical_fields(text)
    print("Extracted Fields:")
    print(json.dumps(medical_fields, indent=4))

    csv_path = r"C:\Users\lanouar\Desktop\assinement_data_science\data\raw\patients.csv"

    append_patient_to_csv(csv_path, medical_fields)
    

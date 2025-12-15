from llama_cpp import Llama
import json

# ✅ Step 1: Load Patient Data
with open("patient_data.json", "r") as f:
    patient_data = json.load(f)

if isinstance(patient_data, list) and len(patient_data) > 0:
    patient_data = patient_data[0]

# ✅ Step 2: Load GGUF Model using llama_cpp
llm = Llama(
    model_path="Med-Alpaca-2-7b-chat.Q4_K_S.gguf",  # Your GGUF model file
    n_ctx=2048,
    n_threads=6,    # Adjust based on your CPU core count
    verbose=False
)

# ✅ Step 3: Prompt Template
def generate_prompt(patient_data):
    return f"""
You are a medical assistant tasked with writing a patient-friendly medical report.
Write the report as a letter directly to the patient. Include:
- Greeting with patient name
- Diagnosis summary
- Explanation of the condition in simple language
- Assessment of severity based on provided data
- Possible complications and risks
- Recommended treatments and interventions
- Follow-up instructions and reminders

Patient Data:
{json.dumps(patient_data, indent=2)}

Report:
"""

# ✅ Step 4: Generate Report
def generate_detailed_report(patient_data, max_tokens=400):
    prompt = generate_prompt(patient_data)

    print("⏳ Generating medical report...")
    response = llm(
        prompt,
        max_tokens=max_tokens,
        temperature=0.6,
        top_p=0.9,
    )
    return response["choices"][0]["text"].strip()

# ✅ Step 5: Print Result
final_report = generate_detailed_report(patient_data)
print("\n📄 Patient Report:\n")
print(final_report)

import pandas as pd
import arviz as az
import os
import json
# -------------------------------
# 1️⃣ Load saved model trace
# -------------------------------
trace = az.from_netcdf("fvc_model_trace.nc")

# -------------------------------
# 2️⃣ Input – Single Patient Test Data
# -------------------------------
patient_data = {
    "Patient": "ID00419637202311204720264",
    "Weeks": 6,             # Current week
    "Age": 70,
    "Sex": "Male",
    "SmokingStatus": "Ex-smoker",
    "FVC_base": 3020,       # First recorded FVC (baseline)
    "Weeks_base": 0         # First scan week (optional/use 0 if unknown)
}

# -------------------------------
# 3️⃣ Convert to DataFrame
# -------------------------------
test_df = pd.DataFrame([patient_data])

# -------------------------------
# 4️⃣ Encode Patient Class (Smoking + Gender)
# -------------------------------
def calculate_patient_class(sex, smoking_status):
    if sex == 'Male':
        return {'Currently smokes': 0, 'Ex-smoker': 1, 'Never smoked': 2}[smoking_status]
    else:
        return {'Currently smokes': 3, 'Ex-smoker': 4, 'Never smoked': 5}[smoking_status]

test_df['Class'] = test_df.apply(lambda row: calculate_patient_class(row['Sex'], row['SmokingStatus']), axis=1)

# -------------------------------
# 5️⃣ Get posterior mean values
# -------------------------------
alpha_mean = trace.posterior['alpha'].mean(dim=("chain", "draw")).values
beta_mean = trace.posterior['beta'].mean(dim=("chain", "draw")).values

# -------------------------------
# 6️⃣ Since this is a SINGLE patient,
# we assign index 0 for alpha[0] and beta[0]
# -------------------------------
pid_index = 0   # First patient in trace

predicted_fvc = alpha_mean[pid_index] + beta_mean[pid_index] * test_df['Weeks'].values[0]

print(f"✅ Predicted FVC for {patient_data['Patient']} at week {patient_data['Weeks']}: {predicted_fvc:.2f}")

json_file = "patient_data.json"
new_data = {"fvc": predicted_fvc}

# If file exists, load old data; else start a new list
if os.path.exists(json_file):
    with open(json_file, "r") as f:
        data = json.load(f)
else:
     data = {}

# ✅ Update / Add new key-value
data.update(new_data)

# Save back to JSON
with open(json_file, "w") as f:
    json.dump(data, f, indent=4)
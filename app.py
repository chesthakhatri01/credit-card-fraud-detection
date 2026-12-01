import streamlit as st
import pandas as pd
import joblib

# Page configuration
st.set_page_config(page_title="Credit Card Fraud Detection", page_icon="💳", layout="centered")

# Model aur Scaler load karein
@st.cache_resource
def load_artifacts():
    model = joblib.load('fraud_detection_model.pkl')
    scaler = joblib.load('amount_scaler.pkl')
    return model, scaler

model, scaler = load_artifacts()

st.title("💳 Credit Card Fraud Detection System")
st.write("Enter Transection details and check Transaction details  is **Genuine** or **Fraud**.")

# Amount Input
amount = st.number_input("Transaction Amount ($)", min_value=0.0, value=149.62, step=0.01)

# V1 - V28 Inputs
st.subheader("PCA Features (V1 - V28)")
st.caption("Paste 28 comma-separated values for testing (genuine sample values are filled in by default):")

default_v = (
    "-1.359807, -0.072781, 2.536347, 1.378155, -0.338321, 0.462388, 0.239599, "
    "0.098698, 0.363787, 0.090794, -0.551600, -0.617801, -0.991390, -0.311169, "
    "1.468177, -0.470401, 0.207971, 0.025791, 0.403993, 0.251412, -0.018307, "
    "0.277838, -0.110474, 0.066928, 0.128539, -0.189115, 0.133558, -0.021053"
)

v_input = st.text_area("V1 to V28 values:", value=default_v, height=110)

if st.button("Check Transaction", type="primary"):
    try:
        v_list = [float(x.strip()) for x in v_input.split(",") if x.strip() != ""]
        
        if len(v_list) != 28:
            st.error(f"Please insert exact 28 values! You entered {len(v_list)} this value")
        else:
            # Exact wahi DataFrame format jo aapke notebook mein hai
            data = {f"V{i}": v_list[i-1] for i in range(1, 29)}
            data["Amount"] = amount
            
            df_new = pd.DataFrame([data])
            df_new["Amount_scaled"] = scaler.transform(df_new[["Amount"]])
            df_new = df_new.drop("Amount", axis=1)
            
            # Prediction aur Probability
            prediction = model.predict(df_new)
            probability = model.predict_proba(df_new)
            
            st.divider()
            if prediction[0] == 1:
                confidence = probability[0][1] * 100
                st.error(f"🚨 **FRAUD detected!** (Confidence: {confidence:.2f}%)")
            else:
                confidence = probability[0][0] * 100
                st.success(f"✅ **Genuine transaction.** (Confidence: {confidence:.2f}%)")
                
    except ValueError:
        st.error("Invalid input! Kripya sirf numbers aur commas (,) ka use karein.")
    except Exception as e:
        st.error(f"Error: {e}")
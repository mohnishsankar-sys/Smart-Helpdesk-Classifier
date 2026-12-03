from pathlib import Path
import json
import pandas as pd
import joblib
import streamlit as st
import matplotlib.pyplot as plt

BASE=Path(__file__).parent
MODEL_DIR=BASE/"models"
DATA_PATH=BASE/"dataset"/"tickets.csv"
LOG_PATH=BASE/"ticket_log.csv"

st.set_page_config(page_title="Smart Helpdesk AI",page_icon="🎫",layout="wide")
st.title("🎫 Smart Helpdesk Ticket Classifier")
st.caption("Automatically classify support tickets by category and priority using machine learning.")

@st.cache_resource
def load_models():
    category=joblib.load(MODEL_DIR/"category_model.pkl")
    priority=joblib.load(MODEL_DIR/"priority_model.pkl")
    return category,priority

def auto_reply(category):
    replies={
        "IT Support":"Thank you for reporting this technical issue. Our IT support team will review your ticket and troubleshoot the problem. Please include your device/location if not already provided.",
        "Fees & Accounts":"Thank you for contacting the accounts team. We will verify your payment details and update you. Please keep your transaction receipt available.",
        "Academics":"Thank you for your academic enquiry. The academic office will review your request and provide an update.",
        "Administration":"Thank you for submitting your administrative request. The office will check the details and get back to you.",
        "Student Portal":"Thank you for reporting the portal issue. Please try resetting your password if applicable. Our support team will review your access issue."
    }
    return replies.get(category,"Thank you. Your ticket has been received and will be reviewed.")

def ensure_log():
    if not LOG_PATH.exists():
        pd.DataFrame(columns=["ticket_text","category","priority","timestamp"]).to_csv(LOG_PATH,index=False)

try:
    category_model,priority_model=load_models()
except Exception:
    st.error("Models are not available yet. First run `python generate_dataset.py` and then `python train.py`.")
    st.stop()

page=st.sidebar.radio("Navigation",["🎯 Classify Ticket","📊 Dashboard","📈 Model Evaluation"])

if page=="🎯 Classify Ticket":
    st.subheader("Submit a support ticket")
    ticket=st.text_area("Describe your issue",placeholder="Example: My Wi-Fi is not connecting in the computer lab...",height=150)
    if st.button("Classify Ticket",type="primary"):
        if len(ticket.strip())<5:
            st.warning("Please enter a more detailed ticket.")
        else:
            category=category_model.predict([ticket])[0]
            priority=priority_model.predict([ticket])[0]
            ensure_log()
            log=pd.read_csv(LOG_PATH)
            new_row={"ticket_text":ticket,"category":category,"priority":priority,"timestamp":pd.Timestamp.now().strftime("%Y-%m-%d %H:%M:%S")}
            log=pd.concat([log,pd.DataFrame([new_row])],ignore_index=True)
            log.to_csv(LOG_PATH,index=False)
            st.success("Ticket classified and saved!")
            col1,col2=st.columns(2)
            col1.metric("Predicted Category",category)
            col2.metric("Predicted Priority",priority)
            st.info("Suggested auto-reply: "+auto_reply(category))
            st.caption("This is an ML prediction. Please review urgent tickets manually.")

elif page=="📊 Dashboard":
    st.subheader("Ticket analytics dashboard")
    ensure_log()
    logged=pd.read_csv(LOG_PATH)
    if DATA_PATH.exists():
        dataset=pd.read_csv(DATA_PATH)
        all_tickets=pd.concat([dataset,logged],ignore_index=True)
    else:
        all_tickets=logged
    if all_tickets.empty:
        st.info("No tickets available yet. Generate dataset or submit a ticket.")
    else:
        c1,c2,c3=st.columns(3)
        c1.metric("Total tickets",len(all_tickets))
        c2.metric("Categories",all_tickets["category"].nunique())
        c3.metric("High priority",int((all_tickets["priority"]=="High").sum()))
        st.markdown("#### Tickets by category")
        category_counts=all_tickets["category"].value_counts()
        st.bar_chart(category_counts)
        st.markdown("#### Tickets by priority")
        priority_counts=all_tickets["priority"].value_counts()
        st.bar_chart(priority_counts)
        st.markdown("#### Recent submitted tickets")
        st.dataframe(logged.tail(20),use_container_width=True)

elif page=="📈 Model Evaluation":
    st.subheader("Model comparison and evaluation")
    metrics_path=MODEL_DIR/"metrics.json"
    if not metrics_path.exists():
        st.warning("Metrics file not found. Run model training first.")
    else:
        with open(metrics_path) as f:
            metrics=json.load(f)
        for target in ["category","priority"]:
            st.markdown(f"### {target.title()} prediction")
            result=metrics[target]
            st.write("Best model:",result["best_model"])
            rows=[]
            for model_name,values in result.items():
                if isinstance(values,dict) and "accuracy" in values:
                    rows.append({"Model":model_name,"Accuracy":values["accuracy"],"Precision":values["precision"],"Recall":values["recall"],"F1-score":values["f1_score"]})
            st.dataframe(pd.DataFrame(rows).set_index("Model"),use_container_width=True)
            st.markdown("#### Confusion matrix – best model")
            best=result[result["best_model"]]
            cm=pd.DataFrame(best["confusion_matrix"],index=best["labels"],columns=best["labels"])
            st.dataframe(cm,use_container_width=True)
            st.markdown("#### Classification report")
            report=best["classification_report"]
            report_df=pd.DataFrame(report).transpose()
            st.dataframe(report_df,use_container_width=True)

st.sidebar.markdown("---")
st.sidebar.caption("Built with Python • scikit-learn • Streamlit")

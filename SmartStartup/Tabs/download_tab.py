from reportlab.platypus import SimpleDocTemplate, Paragraph
from reportlab.lib.styles import getSampleStyleSheet
import os
import streamlit as st 
import numpy as np 
import pickle
import pandas as pd
def generate_pdf(prob, input_data):
        
        st.subheader("Download your Report here....")
        doc = SimpleDocTemplate("report.pdf")
        styles = getSampleStyleSheet()

        content = []

        content.append(Paragraph("Startup Prediction Report", styles["Title"]))
        content.append(Paragraph(f"Success Probability: {prob*100:.2f}%", styles["Normal"]))

        content.append(Paragraph("Input Details:", styles["Heading2"]))

        # for col in input_data.columns:
        #     value = input_data.iloc[0][col]
        #     contt.append(Paragraph(f"{col}: {value}", styles["Normal"]))
        for col, value in input_data.iloc[0].items():
            content.append(
                Paragraph(
                    f"{col}: {value}",
                    styles["Normal"]
                )
            )

        doc.build(content)

        return "report.pdf"
def show_downloads(prob_log, input_data):
    if st.button("Download Report"):
            pdf_file = generate_pdf(prob_log,input_data)
            with open(pdf_file, "rb") as f:
                st.download_button(
                    label = "Download PDF",
                    data = f,
                    file_name = "startup_report.pdf",
                    mime = "appilication/pdf"
                )
            
    def save_data(input_data, prob):
            input_data["Prediction"] = prob
            # file_path = "Data/investment_history.csv"
            BASE_DIR = os.path.dirname(os.path.dirname(__file__))
            file_path = os.path.join(BASE_DIR , "Data", "investment_history.csv")
            
            if os.path.exists(file_path):
                input_data.to_csv(file_path, mode='a',header=False, index=False)
            else:
                input_data.to_csv(file_path,index=False)
            
    if st.button("Save Parameters"):
            save_data(input_data.copy(),prob_log)
            st.success("Data Saves Successfully")
            
    if os.path.exists("Data/investment_history.csv"):
            st.subheader("Past Predictions")
            history = pd.read_csv("Data/investment_history.csv")
            st.dataframe(history.tail(10))
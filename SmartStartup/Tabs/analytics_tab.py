import streamlit as st 
import pandas as pd
import  pickle
import json

def show_analytics(df, knn_model, input_data, log_metrics, knn_metrics, rf_metrics, svm_metrics, xgboost_metrics):
    st.subheader("Similar Startups")
    df = pd.read_csv('Data/startup_dataset.csv')
    distance, indices = knn_model.kneighbors(input_data)
    similar = df.iloc[indices[0]]
    st.dataframe(similar)

    st.subheader("🆚 Model Accuracy(Train vs Test)")

    df_acc = pd.DataFrame({
        "Model": ["Logistic","KNN","Random Forest","SVM","XGBoost"],
        "Train Accuracy":[
            log_metrics["train_accuracy"],
            knn_metrics["train_accuracy"],
            rf_metrics["train_accuracy"],
            svm_metrics["train_accuracy"],
            xgboost_metrics["train_accuracy"]
        ],
        "Test Accuracy":[
            log_metrics["test_accuracy"],
            knn_metrics["test_accuracy"],
            rf_metrics["test_accuracy"],
            svm_metrics["test_accuracy"],
            xgboost_metrics["test_accuracy"]
        ]
    })
    st.dataframe(df_acc)

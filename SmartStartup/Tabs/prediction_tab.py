import streamlit as st
import pandas as pd
import plotly.graph_objects as go   ##for Gauge Chart
import plotly.express as px

def show_prediction(prob_log, log_Model, input_data, knn_prob, rf_prob, svm_prob, xgboost_prob, log_metrics, knn_metrics, rf_metrics, svm_metrics, xgboost_metrics):
    st.subheader("📊Model Comparison")
    colA, colB, colC, colD, colE = st.columns(5)
    colA.metric("Logistic", f"{prob_log*100:.2f}%")
    colB.metric("KNN", f"{knn_prob*100:.2f}%")
    colC.metric("Random Forest", f"{rf_prob*100:.2f}%")
    colD.metric("SVM", f"{svm_prob*100:.2f}%")
    colE.metric("XGBoost", f"{xgboost_prob*100:.2f}%")
    
    if prob_log > 0.5:
        st.success("Startup likely to success")
    else:
        st.error("high risk of failure")
    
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
    # st.dataframe(df_acc)
    
    fig_acc = px.bar(
        df_acc.melt(id_vars="Model"),
        x = "Model",
        y = "value",
        color = "variable",
        barmode = "group",
        title = ""
    )
    st.plotly_chart(fig_acc)

    if prob_log > 0.5:
        st.success("Startup likely to success")
    else:
        st.error("high risk of failure")


    col1,col2 = st.columns(2)

    ##left : prediction 
    with col1:
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = prob_log*100,
            title = {'text':"Success probability"},
            gauge = {'axis':{'range':[0,100]}}
        ))
        st.plotly_chart(fig)
        
    ##Right : Feature Imporantc
    with col2:
        st.subheader("Feature Importance")

        features = [
            "Experience","Team","Funding","Market",
            "Innovation","Marketing","Competition",
            "Industry","Education","Stage","Revenue"
        ]

        importance = log_Model.coef_[0] ##Gets weights (coefficients) from Logistic Regression

        df_imp = pd.DataFrame({
            "Feature": features,
            "Importance": importance
        })

        fig2 = px.bar(df_imp, x="Importance", y="Feature", orientation="h")

        st.plotly_chart(fig2)
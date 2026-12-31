import streamlit as st 
import numpy as np 
import pickle
import json
import pandas as pd
from Tabs.prediction_tab import show_prediction
from Tabs.analytics_tab import show_analytics
from Tabs.explainablitiy_tab import explainabilitiy
from Tabs.download_tab import show_downloads

st.set_page_config(layout="wide")
st. title("🏢Smart Startup Success Predictor")
st.sidebar.header("Startup Parameters")

experience = st.sidebar.slider("Founder Experience",0,25,5)
team = st.sidebar.slider("Team Size",1,150,20)
funding = st.sidebar.slider("Funding(Million $)",0.1,50.0,5.0)
market = st.sidebar.slider("Market Size",1,10,5)
innovation = st.sidebar.slider("Innovation Score",1,10,6)
marketing = st.sidebar.slider("Marketing Budget",0.1,20.0,3.0)
competition = st.sidebar.slider("Competition Level",1,10,5)
revenue = st.sidebar.slider("Revenue Growth",-10,100,20)

##Encoded Categorical placeholders
industry = 1
education = 1
stage = 2

# input_data = np.array([[experience,team,funding,market,innovation,
#                         marketing,competition,revenue,industry,
#                         education,stage]])
input_data = pd.DataFrame([{
    "FounderExperience":experience,
    "TeamSize":team,
    "FundingAmount":funding,
    "MarketSize":market,
    "InnovationScore":innovation,
    "MarketingBudget":marketing,
    "CompetitionLevel":competition,
    "IndustryType":industry,
    "FounderEducation":education,
    "ProductStage":stage,
    "RevenueGrowth":revenue
}])


# print(input_data)
# print(input_data.shape)    ##(1,11)
# print("Founder Experience:", input_data[0][0])
# print("Team Size:", input_data[0][1])
# print("Funding(Million $):", input_data[0][2])
# print("Revenue Growth:", input_data[0][7])

##Make Prediction
def load_models():
    log_Model = pickle.load(open("Models/logistic_model.pkl","rb"))
    knn_model = pickle.load(open("Models/knn_model.pkl","rb"))
    rf_model = pickle.load(open("Models/rf_model.pkl","rb"))
    svm_model = pickle.load(open("Models/svm_model.pkl","rb"))
    xgboost_model = pickle.load(open("Models/XGBoost_model.pkl","rb"))
    return log_Model, knn_model, rf_model, svm_model, xgboost_model

log_Model, knn_model, rf_model, svm_model, xgboost_model = load_models()
prob_log = log_Model.predict_proba(input_data)[0][1]
knn_prob = knn_model.predict_proba(input_data)[0][1]
rf_prob = rf_model.predict_proba(input_data)[0][1]
svm_prob = svm_model.predict_proba(input_data)[0][1]
xgboost_prob = xgboost_model.predict_proba(input_data)[0][1]


def load_data():
    return pd.read_csv("Data/Startup_dataset.csv")

df = load_data()
##load metrics as json
def load_metrics():
    with open("Models/logistic_model.json") as f:
        log_metrics = json.load(f)
    return log_metrics
log_metrics = load_metrics()

def load_metrics():
    with open("Models/knn_model.json") as f:
        knn_metrics = json.load(f)
    return knn_metrics
knn_metrics = load_metrics()

def load_metrics():
    with open("Models/rf_model.json") as f:
        rf_metrics = json.load(f)
    return rf_metrics
rf_metrics = load_metrics()

def load_metrics():
    with open("Models/svm_model.json") as f:
        svm_metrics = json.load(f)
    return svm_metrics
svm_metrics = load_metrics()

def load_metrics():
    with open("Models/XGBoost_model.json") as f:
        xgboost_metrics = json.load(f)
    return xgboost_metrics
xgboost_metrics = load_metrics()


# print(prob_log)
# print("Faliure Rate:",prob_log[0][0])
# print("Success Rate:",prob_log[0][1])


        
tab1, tab2, tab3, tab4 = st.tabs(["🔮Prediction","📊Analytics","📈Explainability","⏬Download"])
with tab1:
    show_prediction(prob_log, log_Model, input_data, knn_prob, rf_prob, svm_prob, xgboost_prob, log_metrics, knn_metrics, rf_metrics, svm_metrics, xgboost_metrics)
with tab2: 
    show_analytics(df, knn_model, input_data, log_metrics, knn_metrics, rf_metrics, svm_metrics, xgboost_metrics)   
with tab3: 
    explainabilitiy()
with tab4:
    show_downloads(prob_log, input_data)
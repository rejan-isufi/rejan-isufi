"""Train a reproducible churn model from IBM Telco CSV or synthetic demo.
Run: streamlit run projects/customer-churn-prediction/app.py
"""
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score

st.title("Customer churn prediction")
upload = st.file_uploader("IBM Telco Customer Churn CSV", type="csv")
num = ["tenure", "MonthlyCharges", "TotalCharges"]
cat = ["Contract", "InternetService"]
@st.cache_data
def demo():
    rng = np.random.default_rng(17)
    n = 1200
    tenure = rng.integers(1, 73, n)
    charges = rng.uniform(20, 120, n).round(2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], n)
    service = rng.choice(["DSL", "Fiber optic", "No"], n)
    p = 1/(1+np.exp(-(-1.3 - .035*tenure + .018*charges + .8*(contract=="Month-to-month"))))
    return pd.DataFrame({"tenure": tenure, "MonthlyCharges": charges, "TotalCharges": tenure*charges,
        "Contract": contract, "InternetService": service, "Churn": np.where(rng.random(n)<p,"Yes","No")})
st.caption("Uploaded data" if upload else "Synthetic demo; metrics do not establish real-world performance.")
df = pd.read_csv(upload) if upload else demo()
if not set(num+cat+["Churn"]).issubset(df.columns):
    st.error("Missing expected Telco columns.")
    st.stop()
df = df[df.Churn.isin(["Yes","No"])].copy()
for col in num:
    df[col] = pd.to_numeric(df[col], errors="coerce")
X = df[num+cat]
y = df.Churn.map({"Yes":1,"No":0})
if len(y)<50 or y.value_counts().min()<10 or y.nunique()!=2:
    st.error("Provide at least 50 records and 10 examples per class.")
    st.stop()
@st.cache_resource
def train(X,y):
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=.2,random_state=42,stratify=y)
    scores = {}
    models = {}
    for name, estimator in [("Logistic regression", LogisticRegression(max_iter=1000)),("Random forest",RandomForestClassifier(n_estimators=120,random_state=42))]:
        prep = ColumnTransformer([
            ("numeric",Pipeline([("impute",SimpleImputer(strategy="median")),("scale",StandardScaler())]),num),
            ("category",Pipeline([("impute",SimpleImputer(strategy="most_frequent")),("encode",OneHotEncoder(handle_unknown="ignore"))]),cat)])
        model = Pipeline([("preprocess",prep),("model",estimator)])
        scores[name] = cross_val_score(model,Xtr,ytr,cv=3,scoring="roc_auc").mean()
        models[name] = model
    winner = max(scores,key=scores.get)
    model = models[winner].fit(Xtr,ytr)
    return winner, scores, model, yte, model.predict(Xte), model.predict_proba(Xte)[:,1]
winner,scores,model,yte,pred,prob = train(X,y)
st.write("Training cross-validation ROC-AUC",scores)
st.write("Selected model:",winner)
st.metric("Held-out ROC-AUC",f"{roc_auc_score(yte,prob):.3f}")
st.dataframe(pd.DataFrame(classification_report(yte,pred,output_dict=True,zero_division=0)).T)
st.dataframe(pd.DataFrame(confusion_matrix(yte,pred,labels=[0,1]),index=["Actual no","Actual yes"],columns=["Predicted no","Predicted yes"]))
tenure = st.number_input("Tenure (months)",0,100,12)
charges = st.number_input("Monthly charges",0.0,500.0,70.0)
total = st.number_input("Total charges",0.0,100000.0,float(tenure*charges))
contract = st.selectbox("Contract",["Month-to-month","One year","Two year"])
service = st.selectbox("Internet service",["DSL","Fiber optic","No"])
row = pd.DataFrame([[tenure,charges,total,contract,service]],columns=num+cat)
st.metric("Estimated churn probability",f"{model.predict_proba(row)[0,1]:.1%}")
st.caption("Educational model; not validated for customer decisions.")

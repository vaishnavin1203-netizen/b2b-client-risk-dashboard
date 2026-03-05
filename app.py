import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, confusion_matrix

st.title("B2B Client Risk Intelligence Dashboard")

# Sample dataset
data = {
"Client_ID":["C101","C102","C103","C104","C105","C106","C107","C108","C109","C110"],
"Industry":["IT","Finance","Healthcare","Retail","IT","Finance","Retail","Healthcare","IT","Retail"],
"Region":["North","South","West","East","South","North","West","East","South","North"],
"Monthly_Usage":[80,30,60,20,75,40,90,35,50,25],
"Payment_Delay_Days":[5,40,10,50,8,25,2,45,15,60],
"Contract_Length":[24,6,12,3,18,9,36,6,15,4],
"Support_Tickets":[1,5,2,7,1,3,0,6,2,8],
"Revenue":[12000,8000,10000,6000,11000,7000,15000,6500,9000,5000],
"Renewal_Status":["Yes","No","Yes","No","Yes","No","Yes","No","Yes","No"]
}

df = pd.DataFrame(data)

# Risk scoring logic
def calculate_risk(row):
    score = 0
    
    if row["Payment_Delay_Days"] > 30:
        score += 3
        
    if row["Monthly_Usage"] < 40:
        score += 2
        
    if row["Contract_Length"] < 12:
        score += 2
        
    if row["Support_Tickets"] > 3:
        score += 2
        
    return score

df["Risk_Score"] = df.apply(calculate_risk, axis=1)

# Risk category
def risk_category(score):
    if score <= 2:
        return "Low Risk"
    elif score <= 5:
        return "Medium Risk"
    else:
        return "High Risk"

df["Risk_Category"] = df["Risk_Score"].apply(risk_category)

# Sidebar filters
st.sidebar.header("Filters")

region = st.sidebar.multiselect("Region", df["Region"].unique())
industry = st.sidebar.multiselect("Industry", df["Industry"].unique())
risk = st.sidebar.multiselect("Risk Category", df["Risk_Category"].unique())

filtered_df = df.copy()

if region:
    filtered_df = filtered_df[filtered_df["Region"].isin(region)]

if industry:
    filtered_df = filtered_df[filtered_df["Industry"].isin(industry)]

if risk:
    filtered_df = filtered_df[filtered_df["Risk_Category"].isin(risk)]

# KPI metrics
st.subheader("Key Metrics")

col1,col2,col3,col4 = st.columns(4)

col1.metric("Total Clients",len(filtered_df))
col2.metric("High Risk Clients",len(filtered_df[filtered_df["Risk_Category"]=="High Risk"]))
col3.metric("Average Revenue",int(filtered_df["Revenue"].mean()))
col4.metric("Total Revenue",int(filtered_df["Revenue"].sum()))

# Risk distribution chart
st.subheader("Risk Category Distribution")

fig,ax = plt.subplots()
filtered_df["Risk_Category"].value_counts().plot(kind="bar",ax=ax)
st.pyplot(fig)

# Industry risk analysis
st.subheader("Industry-wise Risk Analysis")

fig,ax = plt.subplots()
sns.countplot(data=filtered_df,x="Industry",hue="Risk_Category")
st.pyplot(fig)

# Revenue vs risk scatter plot
st.subheader("Revenue vs Risk")

fig,ax = plt.subplots()
sns.scatterplot(data=filtered_df,x="Revenue",y="Risk_Score",hue="Industry")
st.pyplot(fig)

# Machine learning model
df["Renewal_Status"] = df["Renewal_Status"].map({"Yes":1,"No":0})

X = df[["Monthly_Usage","Payment_Delay_Days","Contract_Length","Support_Tickets","Revenue"]]
y = df["Renewal_Status"]

X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.3)

model = DecisionTreeClassifier()
model.fit(X_train,y_train)

pred = model.predict(X_test)

accuracy = accuracy_score(y_test,pred)

st.subheader("Model Accuracy")
st.write(accuracy)

# Confusion matrix
st.subheader("Confusion Matrix")

cm = confusion_matrix(y_test,pred)
st.write(cm)

# Feature importance
st.subheader("Feature Importance")

importance = pd.Series(model.feature_importances_,index=X.columns)
st.bar_chart(importance)

# High risk clients table
st.subheader("Top High Risk Clients")

high_risk = filtered_df[filtered_df["Risk_Category"]=="High Risk"]
st.dataframe(high_risk.head(20))

# Retention strategy button
if st.button("Generate Retention Strategy"):

    st.write("Offer discounts for clients with high payment delays")
    st.write("Assign dedicated account managers to high revenue clients")
    st.write("Provide long-term contract incentives")
    st.write("Improve customer support response time")

# Responsible AI section
st.header("Responsible AI Considerations")

st.write("""
• Predictive models may contain bias depending on the dataset.

• Labeling clients as high risk may affect business relationships.

• Client data privacy must be protected.

• AI predictions should assist decision making, not replace human judgement.
""")
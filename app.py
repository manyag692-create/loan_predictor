import streamlit as st
import pandas as pd
import numpy as np
import os
import plotly.express as px

from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score


# ---------------- CONFIG ----------------

st.set_page_config(
    page_title="Loan AI Dashboard",
    page_icon="💳",
    layout="wide"
)


# ---------------- STYLE ----------------

st.markdown("""
<style>

.main{
background:white;
}

.card{
background:white;
padding:25px;
border-radius:20px;
box-shadow:0px 10px 30px #cccccc;
}

.title{
font-size:45px;
font-weight:bold;
}

</style>
""",unsafe_allow_html=True)



# ---------------- LOAD DATA FIX ----------------


FILE="loan_approval_dataset.csv"


if not os.path.exists(FILE):

    st.error(
        "CSV file not found ❌\n\n"
        "Put loan_approval_dataset.csv in the same folder as app.py"
    )

    st.stop()



df=pd.read_csv(FILE)


df.columns=df.columns.str.strip()



# ---------------- DATA PROCESS ----------------


data=df.copy()


encoders={}


for col in data.select_dtypes(include="object"):

    le=LabelEncoder()

    data[col]=le.fit_transform(data[col])

    encoders[col]=le



target=data.columns[-1]


X=data.drop(
    target,
    axis=1
)

y=data[target]



X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)



model=RandomForestClassifier(
    n_estimators=200,
    random_state=42
)


model.fit(
    X_train,
    y_train
)



accuracy=accuracy_score(
    y_test,
    model.predict(X_test)
)



# ---------------- HEADER ----------------


st.markdown(
"""
<div class="card">

<div class="title">
💳 Loan Approval AI System
</div>

<p>
Machine Learning powered loan prediction dashboard
</p>

</div>
""",
unsafe_allow_html=True
)



# ---------------- METRICS ----------------


a,b,c=st.columns(3)


a.metric(
    "Total Applicants",
    len(df)
)


b.metric(
    "Features",
    X.shape[1]
)


c.metric(
    "Accuracy",
    f"{accuracy*100:.2f}%"
)



tab1,tab2,tab3=st.tabs(
[
"🌐 3D View",
"🤖 Prediction",
"📊 Analysis"
]
)



# ---------------- 3D ----------------


with tab1:


    st.subheader(
        "3D Loan Data Visualization"
    )


    cols=X.columns[:3]


    fig=px.scatter_3d(
        data,
        x=cols[0],
        y=cols[1],
        z=cols[2],
        color=df[target].astype(str),
        height=700
    )


    fig.update_layout(
        template="plotly_white"
    )


    st.plotly_chart(
        fig,
        use_container_width=True
    )





# ---------------- PREDICT ----------------


with tab2:


    st.subheader(
        "Check Loan Eligibility"
    )


    input_data=[]


    for col in X.columns:


        val=st.number_input(
            col,
            value=float(X[col].mean())
        )

        input_data.append(val)



    if st.button(
        "Predict 🚀"
    ):


        result=model.predict(
            np.array(input_data).reshape(1,-1)
        )[0]


        if result==1:

            st.success(
                "Loan Approved ✅"
            )

        else:

            st.error(
                "Loan Rejected ❌"
            )





# ---------------- ANALYSIS ----------------


with tab3:


    left,right=st.columns(2)


    with left:

        fig=px.histogram(
            df,
            x=df.columns[0],
            title="Feature Distribution"
        )

        fig.update_layout(
            template="plotly_white"
        )

        st.plotly_chart(
            fig,
            use_container_width=True
        )



    with right:


        imp=pd.DataFrame({

            "Feature":X.columns,

            "Importance":model.feature_importances_

        }).sort_values(
            "Importance",
            ascending=False
        )


        fig=px.bar(
            imp,
            x="Importance",
            y="Feature",
            orientation="h",
            title="Feature Importance"
        )


        fig.update_layout(
            template="plotly_white"
        )


        st.plotly_chart(
            fig,
            use_container_width=True
        )



st.markdown(
"""
<div class="card">
<center>
Built using Python | ML | Streamlit 🚀
</center>
</div>
""",
unsafe_allow_html=True
)

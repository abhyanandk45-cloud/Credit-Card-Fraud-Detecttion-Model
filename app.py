# Importing Initial libraries:

import joblib
import pandas as pd 
import numpy as np
import streamlit as st

st.set_page_config(page_title='Credit Crad Fraud Detection',layout='centered')
st.title('*****CREDIT CARD FRAUD DETECTION APP*****')
st.write("Select the Thresold and row Input to see predections")

@st.cache_resource
def load_model():
    return joblib.load('CC_Fraud_Detection.joblib')

@st.cache_data
def load_data():
    return pd.read_csv('sample_dataset.csv')

model=load_model()
sample_dataset=load_data()

# Define Thresold 
st.sidebar.header("Model Setting")
Thresold=st.sidebar.slider(label='Decision Thresold',min_value=0.05,max_value=0.95,value=0.60,step=0.05)

# creating two tabs one for manual row selection and other for file uplodaing for batch predection

tab1,tab2=st.tabs(['Select sample Row', "Upload Csv to see Batch predection"])

# Tab1 : Manaul row selection  to see the predection
with tab1:

    st.subheader("Single Transaction predection")
    selected_indx=st.selectbox('selecet the Row number form sample dataset:',sample_dataset.index)
    selected_row=sample_dataset.iloc[[selected_indx]] # we have input row as per selection

    # To see the selected Features 
    st.dataframe(selected_row)

    # Find proablity of fraud and if it is greater the selected thresold then  flag that txn as "FRAUD"

    if st.button("Predict the selected Row"):

        fraud_proab=model.predict_proba(selected_row)[0][1]
        predection=1 if fraud_proab>Thresold else 0

        if predection==1:
            st.error(f" ***Fraud Detected*** [Fraud Proablity: {fraud_proab:.2%} ] > [Thresold: {Thresold:.2f}]")
        else:
            st.success(f" **LEGITIMATE TRANSACTION*** [Fraud proablity: {fraud_proab:.2%}] < [Thresold: {Thresold:.2f}]")


# Tab 1 : Batch predection uiing file uploading

with tab2:
    st.subheader("Upload the file to see predections")

    # using file_uploader to upload the file 

    uploaded_file=st.file_uploader("sample_dataset.csv")

    if uploaded_file is not None:
        batch_df=pd.read_csv(uploaded_file)

        farud_proab=model.predict_proba(batch_df)[:,1] # we only need the proablity of fraud[1]
        fraud_predection=(farud_proab>=Thresold).astype(int) # converting the True to 1 and False to 0
        
            # Building the result Set aand making predection to 1t column for easy viweing 
        
        result_df=batch_df.copy()
        result_df.insert(0,'Fraud_proablity',np.round(farud_proab,2))
        result_df.insert(0,'fraud_predection',np.where(fraud_predection==1,'Fraud[1]','Legitimate[0]'))
        
            # Summary metrics
        
        Total_txn=len(result_df)
        Fraud_count=fraud_predection.sum()
        Legitimate_count=Total_txn-Fraud_count
        
        col1,col2,col3=st.columns(3)
        col1.metric("Total Transaction", Total_txn)
        col2.metric('Total farud Transactions', Fraud_count)
        col3.metric('Toatl legitimate Transctions', Legitimate_count)
        
        st.write("** Predection Results:***")
        st.dataframe(result_df)
        
            # Download button for Predicted CSV
        
        csv_output=result_df.to_csv(index=False)
        st.download_button(label='Download predection as CSV',data=csv_output,file_name="Fraud_Predection.csv")
        
        
        
        
        
        
        
        
            
            
        
        
        
        
        
        
        
    

    
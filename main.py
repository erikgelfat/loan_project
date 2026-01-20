import pandas as pd
import streamlit as st
import os
import joblib
from sklearn.pipeline import Pipeline
import numpy as np


MODEL_PATH = 'loan.joblib'


@st.cache_resource
def load_model() -> Pipeline:
    """
    Load the trained loan approval model from disk.

    Uses Streamlit's resource cache so the model is loaded once per app session
    (instead of reloading on every rerun).

    Returns
    -------
    Pipeline
        The trained scikit-learn Pipeline loaded from MODEL_PATH.

    Raises
    ------
    FileNotFoundError
        If MODEL_PATH does not exist.
    """
    return joblib.load(MODEL_PATH)


def set_page() -> None:
    """
    Configure and render the Streamlit page header.

    Sets basic page configuration (title, icon, layout) and renders the main
    title at the top of the app.
    """
    st.set_page_config (
        page_title='Loan Approval Checker',
        page_icon='🏦',
        layout='centered'
    )
    st.title('🏦 Loan Approval Checker')


def check_model_exist() -> None:
    """
    Verify that the trained model file exists before running predictions.

    If the model file is missing, shows user-facing warnings/errors and stops
    execution using st.stop() to prevent downstream failures.
    """
    if not os.path.exists(MODEL_PATH):
        st.warning('The system is initializing, please wait')
        st.error('The model file was not found. Please train the model and save it before running the app.')
        st.stop()


def predict_loan(x : np.ndarray) -> None:
    """
    Predict loan approval for a single input sample and display the result.

    Parameters
    ----------
    x : np.ndarray
        Feature array of shape (1, 6) containing:
        [ApplicantIncome, CoapplicantIncome, LoanAmount, Loan_Amount_Term,
         Credit_History, Married]

    Notes
    -----
    The model is expected to output a label 'Y' for approved and something else
    (commonly 'N') for denied.
    """
    model = load_model()
    answer = model.predict(x)[0]
    if answer == 'Y':
        st.success('✅ loan approved!')
    else:
        st.error('❌ loan denied!')


def create_form() -> None:
    """
    Render the loan application input form and trigger prediction on submit.

    Collects user input via Streamlit widgets inside a form. When submitted,
    builds a single-row feature matrix (shape: (1, 6)) in the expected model
    input order and calls predict_loan().
    """
    with st.form('loan_form'):
        st.subheader('Loan Application Details')

        applicant_income = st.number_input(
            'Applicant Income (monthly)',
            min_value=0.0,
            value=5000.0,
            step=100.0
        )

        coapplicant_income = st.number_input(
            'Coapplicant Income (monthly)',
            min_value=0.0,
            value=0.0,
            step=100.0
        )

        loan_amount = st.number_input(
            'Requested Loan Amount',
            min_value=0.0,
            value=150.0,
            step=10.0
        )

        loan_term = st.number_input(
            'Loan Term (months)',
            min_value=1.0,
            value=360.0,
            step=12.0
        )

        credit_history = st.selectbox(
            'Credit History',
            options=[1, 0],
            index=0,
            format_func=lambda x: 'Exists (1)' if x == 1 else 'Does not exist (0)'
        )
        married = st.selectbox(
            'Marital Status',
            options=[1, 0],
            index=0,
            format_func=lambda x: 'Yes' if x == 1 else 'No'
        )
        submitted = st.form_submit_button('Check Loan Eligibility')
    if submitted:
        x = np.array([[float(applicant_income), float(coapplicant_income), float(loan_amount), float(loan_term), int(credit_history), int(married)]])
        predict_loan(x)



def main() -> None:
    set_page()
    check_model_exist()
    create_form()


if __name__ == '__main__':
    main()
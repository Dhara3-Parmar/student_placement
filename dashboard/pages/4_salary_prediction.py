import os
import json
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Salary Prediction', layout='wide')

st.title('Student Salary Package Prediction')
st.write('Predict the expected salary package (in LPA) for a placed student using regression models.')

models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models'))

with open(os.path.join(models_dir, 'encoders.pkl'), 'rb') as f:
    encoders = pickle.load(f)

with open(os.path.join(models_dir, 'feature_columns.json'), 'r') as f:
    feature_columns = json.load(f)

with open(os.path.join(models_dir, 'random_forest.pkl'), 'rb') as f:
    rf_model = pickle.load(f)

with open(os.path.join(models_dir, 'decision_tree.pkl'), 'rb') as f:
    dt_model = pickle.load(f)

with open(os.path.join(models_dir, 'linear_regression.pkl'), 'rb') as f:
    lr_model = pickle.load(f)

model_choice = st.selectbox(
    'Select Regression Model',
    ['Random Forest Regressor', 'Decision Tree Regressor', 'Linear Regression']
)

col1, col2, col3 = st.columns(3)

with col1:
    cgpa = st.number_input('CGPA', min_value=0.0, max_value=10.0, value=7.8, step=0.1)
    branch = st.selectbox('Branch', list(encoders['branch'].classes_))
    college_tier = st.selectbox('College Tier', list(encoders['college_tier'].classes_))
    internships_count = st.number_input('Internships Count', min_value=0, max_value=10, value=2, step=1)

with col2:
    projects_count = st.number_input('Projects Count', min_value=0, max_value=20, value=3, step=1)
    certifications_count = st.number_input('Certifications Count', min_value=0, max_value=20, value=2, step=1)
    coding_skill_score = st.slider('Coding Skill Score', min_value=0, max_value=100, value=78)
    aptitude_score = st.slider('Aptitude Score', min_value=0, max_value=100, value=75)

with col3:
    communication_skill_score = st.slider('Communication Skill Score', min_value=0, max_value=100, value=75)
    mock_interview_score = st.slider('Mock Interview Score', min_value=0, max_value=100, value=75)
    attendance_percentage = st.slider('Attendance Percentage', min_value=0, max_value=100, value=85)
    backlogs = st.number_input('Backlogs', min_value=0, max_value=15, value=0, step=1)

if st.button('Predict Salary'):
    branch_encoded = encoders['branch'].transform([branch])[0]
    tier_encoded = encoders['college_tier'].transform([college_tier])[0]

    input_data = pd.DataFrame([{
        'cgpa': cgpa,
        'branch': branch_encoded,
        'college_tier': tier_encoded,
        'internships_count': internships_count,
        'projects_count': projects_count,
        'certifications_count': certifications_count,
        'coding_skill_score': coding_skill_score,
        'aptitude_score': aptitude_score,
        'communication_skill_score': communication_skill_score,
        'mock_interview_score': mock_interview_score,
        'attendance_percentage': attendance_percentage,
        'backlogs': backlogs
    }])[feature_columns]

    if model_choice == 'Linear Regression':
        predicted_salary = lr_model.predict(input_data)[0]
    elif model_choice == 'Decision Tree Regressor':
        predicted_salary = dt_model.predict(input_data)[0]
    else:
        predicted_salary = rf_model.predict(input_data)[0]

    st.success('Predicted Salary Package: ' + str(round(predicted_salary, 2)) + ' LPA')
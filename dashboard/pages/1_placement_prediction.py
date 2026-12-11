import os
import json
import pickle
import pandas as pd
import streamlit as st

st.set_page_config(page_title='Placement Prediction', layout='wide')

st.title('Student Placement Prediction')
st.write('Predict whether a student will be Placed or Not Placed using classification models.')

models_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', 'models'))

with open(os.path.join(models_dir, 'encoders.pkl'), 'rb') as f:
    encoders = pickle.load(f)

with open(os.path.join(models_dir, 'feature_columns.json'), 'r') as f:
    feature_columns = json.load(f)

with open(os.path.join(models_dir, 'scaler_cls.pkl'), 'rb') as f:
    scaler_cls = pickle.load(f)

with open(os.path.join(models_dir, 'placement_random_forest.pkl'), 'rb') as f:
    rf_clf = pickle.load(f)

with open(os.path.join(models_dir, 'placement_decision_tree.pkl'), 'rb') as f:
    dt_clf = pickle.load(f)

with open(os.path.join(models_dir, 'placement_logistic_regression.pkl'), 'rb') as f:
    lr_clf = pickle.load(f)

model_choice = st.selectbox(
    'Select Classification Model',
    ['Random Forest Classifier', 'Decision Tree Classifier', 'Logistic Regression']
)

col1, col2, col3 = st.columns(3)

with col1:
    cgpa = st.number_input('CGPA', min_value=0.0, max_value=10.0, value=7.5, step=0.1)
    branch = st.selectbox('Branch', list(encoders['branch'].classes_))
    college_tier = st.selectbox('College Tier', list(encoders['college_tier'].classes_))
    internships_count = st.number_input('Internships Count', min_value=0, max_value=10, value=1, step=1)

with col2:
    projects_count = st.number_input('Projects Count', min_value=0, max_value=20, value=2, step=1)
    certifications_count = st.number_input('Certifications Count', min_value=0, max_value=20, value=2, step=1)
    coding_skill_score = st.slider('Coding Skill Score', min_value=0, max_value=100, value=70)
    aptitude_score = st.slider('Aptitude Score', min_value=0, max_value=100, value=70)

with col3:
    communication_skill_score = st.slider('Communication Skill Score', min_value=0, max_value=100, value=75)
    mock_interview_score = st.slider('Mock Interview Score', min_value=0, max_value=100, value=70)
    attendance_percentage = st.slider('Attendance Percentage', min_value=0, max_value=100, value=80)
    backlogs = st.number_input('Backlogs', min_value=0, max_value=15, value=0, step=1)

if st.button('Predict Placement'):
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

    if model_choice == 'Logistic Regression':
        input_scaled = scaler_cls.transform(input_data)
        prediction = lr_clf.predict(input_scaled)[0]
        probabilities = lr_clf.predict_proba(input_scaled)[0]
    elif model_choice == 'Decision Tree Classifier':
        prediction = dt_clf.predict(input_data)[0]
        probabilities = dt_clf.predict_proba(input_data)[0]
    else:
        prediction = rf_clf.predict(input_data)[0]
        probabilities = rf_clf.predict_proba(input_data)[0]

    status_label = encoders['placement_status'].inverse_transform([prediction])[0]
    placed_index = list(encoders['placement_status'].classes_).index('Placed')
    placed_prob = round(probabilities[placed_index] * 100, 2)

    if status_label == 'Placed':
        st.success('Prediction: Placed')
    else:
        st.error('Prediction: Not Placed')

    st.write('Placement Probability:', str(placed_prob) + '%')
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import Prediction

model=joblib.load("Model/random_forest_14.joblib")

st.set_page_config(
    page_title="Accident Severity Prediction",
    page_icon="🚨",
    layout="centered"
)

st.title("🚑 Accident Severity Prediction System")

with st.form("accident_form"):
    hour=st.slider("Accident Hour",0,23)

    day=st.selectbox("Day",
    ["Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday"])

    driver_age=st.selectbox("Driver Age",
    ["18-30",
    "31-50",
    "Over 51",
    "Under 18",
    "Unknown"])

    experience=st.selectbox("Driving Experience",
    ["Below 1yr",
    "1-2yr",
    "2-5yr",
    "5-10yr",
    "Above 10yr"])

    vehicle=st.selectbox("Vehicle Type",
    ["Automobile",
    "Motorcycle",
    "Taxi",
    "Bicycle",
    "Other"])

    service=st.selectbox("Vehicle Service Year",
    ["Below 1yr",
    "1-2yr",
    "2-5yrs",
    "5-10yrs",
    "Above 10yrs"])

    area=st.selectbox("Accident Area",
    ["Residential areas",
    "Office areas",
    "Other"])

    lanes=st.selectbox("Road Lanes",
    ['Double carriageway (median)',
    'One way',
    'Two-way (divided with broken lines road marking)',
    'Two-way (divided with solid lines road marking)',
    'Undivided Two way',
    'Unknown',
    'other'])

    junction=st.selectbox("Junction",
    ["Crossing",
    "T Shape",
    "X Shape",
    "No junction"])

    collision=st.selectbox("Collision Type",
    [ "Vehicle with vehicle collision",
    "Collision with  animals",
    "Other"])

    cause=st.selectbox("Cause",
    ["Overtaking",
    "Overspeed",
    "Driving carelessly",
    "Other"])

    casualties=st.number_input("Casualties",1,10)

    vehicles=st.number_input("Vehicles involved",1,10)

    light=st.selectbox("Light Condition",
    ["Daylight",
    "Darkness - lights lit",
    "Darkness - no lighting",
    "Darkness - lights unlit"
    ])

    submit=st.form_submit_button("Predict")
   

if submit:
    input_data=pd.DataFrame(
    [[
    day,
    driver_age,
    experience,
    vehicle,
    service,
    area,
    lanes,
    junction,
    collision,
    cause,
    hour,
    casualties,
    vehicles,
    light
    ]],
    columns=[
    'Day_of_week',
    'Age_band_of_driver',
    'Driving_experience',
    'Type_of_vehicle',
    'Service_year_of_vehicle',
    'Area_accident_occured',
    'Lanes_or_Medians',
    'Types_of_Junction',
    'Type_of_collision',
    'Cause_of_accident',
    'Hour',
    'Number_of_casualties',
    'Number_of_vehicles_involved',
    'Light_conditions'
    ])
    
    # print(input_data)
    result=Prediction.get_prediction(input_data,model)

    if result=="Fatal":
        st.error(f"Accident Severity : {result} 🚨")

    elif result=="Serious":
        st.warning(f"Accident Severity : {result} ⚠️")

    else:
        st.success(f"Accident Severity : {result} ✅")
import joblib
import pandas as pd

encoders = joblib.load("Model/feature_encoders.joblib")

target_encoder = joblib.load("Model/target_encoder.joblib")
def get_prediction(data, model):

    categorical_columns = [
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
        'Light_conditions'
    ]


    for col in categorical_columns:
        print(col, data[col].values)
        data[col] = encoders[col].transform(data[col])

    prediction = model.predict(data)

    return target_encoder.inverse_transform(prediction)[0]
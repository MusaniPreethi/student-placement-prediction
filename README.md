# Student Placement Prediction System

Predicts whether a student is likely to be placed, using Logistic Regression.

## Run it
    pip install -r requirements.txt
    python generate_data.py
    python train.py
    streamlit run app.py

## Files
- generate_data.py: makes 1000 synthetic student records
- train.py: cleans data, trains, tests, saves charts and model
- app.py: dashboard

## Results
Accuracy is 79% on 200 unseen students. Always guessing "placed" gets 52.5%.

## Limitation
The data is synthetic (made by a formula plus random noise), so the results do not
prove anything about real placements. Next step: train on real college data.

import streamlit as st
import pandas as pd
import joblib
import numpy as np

# Load the FULL PIPELINE (important!)
try:
    pipeline = joblib.load('Titanic_pipeline.pkl')
    st.success("✅ Pipeline loaded successfully!")
except:
    st.error("❌ Error: Could not load 'titanic_pipeline.pkl'")
    st.stop()

# App title and description
st.title('🚢 Titanic Survival Predictor')
st.markdown("Using your machine learning pipeline with 5 features")

# Create input widgets
st.sidebar.header('Passenger Details')
pclass = st.sidebar.selectbox('Passenger Class', [1, 2, 3], index=0)
sex = st.sidebar.radio('Gender', ['male', 'female'], index=0)
age = st.sidebar.slider('Age', 0.0, 100.0, 30.0, step=0.5)
fare = st.sidebar.slider('Fare (USD)', 0.0, 600.0, 32.0, step=1.0)
embarked = st.sidebar.selectbox('Embarked', ['C', 'Q', 'S'], index=2)

# Create input DataFrame matching training format
input_df = pd.DataFrame({
    'Pclass': [pclass],
    'Sex': [sex],
    'Age': [age],
    'Fare': [fare],
    'Embarked': [embarked]
})

# Display raw input
st.subheader("Raw Input Features")
st.dataframe(input_df)

# Make prediction
if st.sidebar.button('Predict Survival'):
    try:
        # Get prediction
        prediction = pipeline.predict(input_df)
        probabilities = pipeline.predict_proba(input_df)
        
        # Display results
        st.subheader('Prediction Result')
        if prediction[0] == 1:
            st.success(f'✅ SURVIVED ({probabilities[0][1]*100:.1f}%)')
            st.balloons()
        else:
            st.error(f'❌ DID NOT SURVIVE ({probabilities[0][0]*100:.1f}%)')
        
        # Show probability distribution
        prob_df = pd.DataFrame({
            'Outcome': ['Perished', 'Survived'],
            'Probability': probabilities[0]
        })
        st.bar_chart(prob_df.set_index('Outcome'))
        
        # Show transformed features
        try:
            # Extract transformed features from pipeline
            preprocessor = pipeline.named_steps['preprocessor']
            transformed = preprocessor.transform(input_df)
            
            # Get feature names
            num_features = ['Pclass', 'Age', 'Fare']
            cat_features = preprocessor.named_transformers_['cat'].named_steps['oneHot'].get_feature_names_out(['Sex', 'Embarked'])
            all_features = list(num_features) + list(cat_features)
            
            # Display transformed data
            st.subheader("Transformed Features")
            st.dataframe(pd.DataFrame(transformed, columns=all_features))
            
        except Exception as e:
            st.warning(f"Couldn't show transformed features: {str(e)}")
            
    except Exception as e:
        st.error(f"Prediction failed: {str(e)}")
        st.write("Ensure you saved the FULL pipeline, not just the model")

# Add debug info
if st.checkbox('Show pipeline structure'):
    st.subheader("Pipeline Steps")
    st.write(pipeline)

# Add image
st.image('https://upload.wikimedia.org/wikipedia/commons/thumb/f/fd/RMS_Titanic_3.jpg/800px-RMS_Titanic_3.jpg', 
         caption='RMS Titanic', width=500)
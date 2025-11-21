import streamlit as st #Streamlit is a Python framework to build simple web apps for Machine Learning/Data Science.
import numpy as np
import joblib #Joblib is a library for saving and loading ML models.
from sklearn.preprocessing import StandardScaler
from PIL import Image #Pillow is a Python library for image processing.

# Load pre-trained logistic regression model and scaler
@st.cache_resource # it is a decorator, Keep this heavy thing in memory so I don’t reload it again"
def load_model():
    model = joblib.load("My_Model.pkl")
    scaler = joblib.load("My_Scaler.pkl")
    return model, scaler

model, scaler = load_model()

def preprocess_image(image):
    image = image.convert('L')  # Convert to grayscale
    image = image.resize((64, 64))  # Resize using PIL
    image = np.array(image).flatten().reshape(1, -1)  # Flatten for logistic regression
    image = scaler.transform(image)  # Apply standard scaler
    return image

st.title("**Detecting Happiness**")

uploaded_file = st.file_uploader("Upload an Image", type=["jpg", "png", "jpeg"])

if uploaded_file is not None:
    # Open image using PIL
    img = Image.open(uploaded_file)
    st.image(img, caption="Uploaded Image")
    
    # Preprocess image and make prediction
    processed_img = preprocess_image(img)
    prediction_proba = model.predict_proba(processed_img)[0][1]  # Get probability of smiling
    prediction = model.predict(processed_img)
    
    # Display result
    smile_score = int(prediction_proba * 100)
    st.slider("Smile Score", 0, 100, smile_score, disabled=True)
    
    if prediction[0] == 1:
        st.success(f"😊 The person is Smiling! (Confidence: {smile_score}%)")
    else:
        st.warning(f"😐 The person is Not Smiling. (Confidence: {smile_score}%)")
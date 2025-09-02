from flask import Flask, request, render_template
import joblib
import numpy as np
from scipy.sparse import hstack
import logging
import traceback

# Set up logging
logging.basicConfig(level=logging.DEBUG)
logger = logging.getLogger(__name__)

# Initialize Flask app
app = Flask(__name__)
app.debug = True


# Load saved model + vectorizers + encoders
try:
    logger.info("Starting to load models and vectorizers...")
    
    logger.debug("Loading main model...")
    model = joblib.load("fraud_model.pkl")
    
    logger.debug("Loading text vectorizers...")
    vectorizer_profile = joblib.load("vectorizer_profile.pkl")
    vectorizer_desc = joblib.load("vectorizer_desc.pkl")
    vectorizer_req = joblib.load("vectorizer_req.pkl")
    vectorizer_benefits = joblib.load("vectorizer_benefits.pkl")

    logger.debug("Loading label encoders...")
    le_country = joblib.load("le_country.pkl")
    le_city = joblib.load("le_city.pkl")
    le_ind = joblib.load("le_ind.pkl")
    le_func = joblib.load("le_func.pkl")
    
    logger.info("All models loaded successfully!")
except Exception as e:
    logger.error(f"Error loading models: {str(e)}")
    logger.error(f"Traceback: {traceback.format_exc()}")
    raise RuntimeError(f"Failed to initialize models: {str(e)}")




@app.route("/")
def home():
    return render_template("index.html")





@app.route("/predict", methods=["POST"])
def predict():
    logger.info("Received prediction request")
    try:
        # Log the form data (excluding sensitive information)
        logger.debug(f"Form fields received: {list(request.form.keys())}")
        
        # Required fields list
        required_fields = [
            'profile', 'description', 'requirements', 'benefits',
            'telecommuting', 'has_logo', 'has_questions', 'title_cluster',
            'employment_type_enc', 'required_experience_enc', 'required_education_enc',
            'industry', 'function', 'country', 'city'
        ]

        # Check for missing fields
        missing_fields = [field for field in required_fields if not request.form.get(field)]
        if missing_fields:
            missing_list = ", ".join(missing_fields)
            return render_template("index.html", 
                                prediction_text=f"⚠️ Please fill in all required fields: {missing_list}",
                                error=True)

        # 1️⃣ Get user input and validate
        try:
            profile = request.form["profile"]
            desc = request.form["description"]
            req = request.form["requirements"]
            benefits = request.form["benefits"]

            # Convert numeric fields and validate
            telecommuting = int(request.form["telecommuting"])
            has_logo = int(request.form["has_logo"])
            has_questions = int(request.form["has_questions"])
            title_cluster = int(request.form["title_cluster"])
            employment_type_enc = int(request.form["employment_type_enc"])
            required_experience_enc = int(request.form["required_experience_enc"])
            required_education_enc = int(request.form["required_education_enc"])

            # Validate binary fields
            for field, value in [("telecommuting", telecommuting), 
                               ("has_logo", has_logo), 
                               ("has_questions", has_questions)]:
                if value not in [0, 1]:
                    return render_template("index.html", 
                                        prediction_text=f"⚠️ {field} must be either 0 or 1",
                                        error=True)

            industry = request.form["industry"]
            function = request.form["function"]
            country = request.form["country"]
            city = request.form["city"]

        except ValueError as e:
            return render_template("index.html", 
                                prediction_text="⚠️ Please enter valid numeric values for all number fields",
                                error=True)

        # 2️⃣ Transform text into TF-IDF with error handling
        try:
            X_profile = vectorizer_profile.transform([profile]) if profile.strip() else vectorizer_profile.transform([""])
            X_desc = vectorizer_desc.transform([desc]) if desc.strip() else vectorizer_desc.transform([""])
            X_req = vectorizer_req.transform([req]) if req.strip() else vectorizer_req.transform([""])
            X_benefits = vectorizer_benefits.transform([benefits]) if benefits.strip() else vectorizer_benefits.transform([""])
        except Exception as e:
            return render_template("index.html", 
                                prediction_text=f"⚠️ Error processing text input: {str(e)}",
                                error=True)

        # 3️⃣ Encode categorical values with validation
        try:
            ind_enc = le_ind.transform([industry]) if industry in le_ind.classes_ else [0]
            func_enc = le_func.transform([function]) if function in le_func.classes_ else [0]
            country_enc = le_country.transform([country]) if country in le_country.classes_ else [0]
            city_enc = le_city.transform([city]) if city in le_city.classes_ else [0]
        except Exception as e:
            return render_template("index.html", 
                                prediction_text=f"⚠️ Error processing categorical values: {str(e)}",
                                error=True)

        # 4️⃣ Combine structured features
        try:
            structured = np.array([[telecommuting, has_logo, has_questions, title_cluster,
                                employment_type_enc, required_experience_enc, required_education_enc,
                                ind_enc[0], func_enc[0], country_enc[0], city_enc[0]]])

            # 5️⃣ Merge everything
            X_final = hstack([X_profile, X_desc, X_req, X_benefits, structured])

            # 6️⃣ Predict
            prediction = model.predict(X_final)[0]

            result = "⚠️ Fraudulent Job Posting" if prediction == 1 else "✅ Legit Job Posting"
            return render_template("index.html", prediction_text=result)

        except Exception as e:
            return render_template("index.html", 
                                prediction_text=f"⚠️ Error making prediction: {str(e)}",
                                error=True)
                                
    except Exception as e:
        return render_template("index.html", 
                            prediction_text=f"⚠️ An unexpected error occurred: {str(e)}",
                            error=True)

if __name__ == "__main__":
    app.run(host='0.0.0.0', port=8080, debug=True)

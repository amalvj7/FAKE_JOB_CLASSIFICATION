# Fake Job Posting Detection System 🔍

This project is a machine learning-based web application that helps detect fraudulent job postings. It uses Natural Language Processing (NLP) and machine learning techniques to analyze various aspects of job postings and predict whether they are legitimate or fraudulent.

## 🌟 Features

- Real-time job posting analysis
- Text processing of multiple job posting fields:
  - Company Profile
  - Job Description
  - Requirements
  - Benefits
- Analysis of job characteristics:
  - Telecommuting options
  - Company logo presence
  - Screening questions
  - Employment type
  - Required experience
  - Required education
- Location-based features (Country and City)
- Industry and Function classification

## 🛠️ Technology Stack

- **Backend**: Python, Flask
- **Frontend**: HTML, CSS
- **Machine Learning**: 
  - Scikit-learn
  - Natural Language Processing (TF-IDF Vectorization)
  - Joblib for model serialization
- **Data Processing**: NumPy, SciPy

## 📂 Project Structure

```
FRAUD_APP/
├── app.py                      # Flask application
├── templates/
│   └── index.html             # Web interface
├── fraud_model.pkl            # Trained ML model
├── vectorizer_profile.pkl     # TF-IDF vectorizer for company profile
├── vectorizer_desc.pkl        # TF-IDF vectorizer for job description
├── vectorizer_req.pkl         # TF-IDF vectorizer for requirements
├── vectorizer_benefits.pkl    # TF-IDF vectorizer for benefits
├── le_country.pkl            # Label encoder for country
├── le_city.pkl              # Label encoder for city
├── le_ind.pkl              # Label encoder for industry
└── le_func.pkl            # Label encoder for function
```

## 🚀 Setup and Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/amalvj7/FAKE_JOB_CLASSIFICATION.git
   cd FAKE_JOB_CLASSIFICATION
   ```

2. Create a virtual environment:
   ```bash
   python -m venv .venv
   .venv\Scripts\activate  # Windows
   source .venv/bin/activate  # Linux/Mac
   ```

3. Install dependencies:
   ```bash
   pip install flask scikit-learn joblib numpy scipy
   ```

4. Run the application:
   ```bash
   python app.py
   ```

5. Open your browser and navigate to `http://127.0.0.1:8080`

## 💡 How to Use

1. Fill in the job posting details in the web form:
   - Enter the company profile
   - Provide the job description
   - List the requirements
   - Specify the benefits
   - Fill in other job characteristics

2. Click "Analyze Job Posting" to get the prediction

3. The system will classify the job posting as either:
   - ✅ Legitimate Job Posting
   - ⚠️ Fraudulent Job Posting

## 🔬 Model Training

The model was trained using the following steps (detailed in `fake.ipynb`):

1. Data preprocessing
   - Text cleaning and normalization
   - TF-IDF vectorization of text fields
   - Label encoding of categorical variables
   - Feature engineering

2. Model training and evaluation
   - Feature selection
   - Model selection and optimization
   - Performance evaluation

## ⚠️ Important Notes

- The model provides predictions based on patterns learned from historical data
- Always use additional verification methods when evaluating job postings
- Keep the model and vectorizers updated with new data

## 🤝 Contributing

Feel free to contribute to this project:
1. Fork the repository
2. Create your feature branch
3. Commit your changes
4. Push to the branch
5. Open a pull request

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.

## 📞 Contact

- Developer: Amal VJ
- GitHub: [amalvj7](https://github.com/amalvj7)

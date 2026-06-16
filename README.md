# Fake News Detection using Machine Learning

This project detects whether a news article is Fake or True using NLP + ML models.

## Dataset
Dataset used: Fake.csv + True.csv 
Source: Google Drive [Link](https://drive.google.com/file/d/1zam0nCZMt_udcDs1Le9p24ApYGuM2csX/view?usp=sharing)
Note: Due to GitHub file size limits, dataset is hosted on Google Drive.

## Tech Stack
- Python 
- Pandas, NumPy
- Scikit-learn
- TF-IDF Vectorizer
- Logistic Regression, Decision Tree

## Project Steps
1. **Data Loading**: Loaded Fake and True news datasets
2. **Data Cleaning**: Removed title, subject, date columns 
3. **Text Preprocessing**: Lowercase, removed URLs, special characters
4. **Feature Extraction**: TF-IDF Vectorization with 5000 features
5. **Train-Test Split**: 75% train, 25% test
6. **Models Trained**: 
   - Logistic Regression with GridSearchCV
   - Decision Tree Classifier
7. **Evaluation**: Classification Report + Accuracy Score

## Results
Logistic Regression gave the best accuracy after hyperparameter tuning.

## How to Run
1. Download dataset from Google Drive link above
2. Run the Jupyter notebook `Q4-Fake_News_Detection_and_...ipynb` in Google Colab
3. Mount Google Drive to access dataset

## Author
debanjaliprasad400-cmd

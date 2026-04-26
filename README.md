# Placement Prediction and Analysis System

## Project Overview
This project is an end-to-end Flask + Machine Learning application for placement prediction and academic analytics.

The system:
- Predicts placement status for an individual student
- Estimates placement probability using a trained RandomForest model
- Ranks students by predicted placement chance
- Filters students by academic and skill thresholds
- Performs skill gap analysis using real placement labels from the dataset
- Shows dashboard visualizations and evaluation metrics

The project is designed for mini-project/viva demonstration with practical ML workflow, data preprocessing, and interpretable insights.

## Core Features
- Prediction System
	- Real model inference from `model/model.pkl`
	- Probability output using `predict_proba`
	- Result page with status and recommendations
- Analysis System
	- Placement distribution, CGPA trend, skill trend, and correlation heatmap
	- Skill gap analysis between placed and not placed groups
	- Top skills to improve with percentage gap
- Ranking and Filtering
	- Student ranking by placement probability
	- Dynamic filtering by CGPA, coding score, internships, and projects
	- Pagination for faster UI response on large datasets
- Evaluation Metrics
	- Accuracy, confusion matrix, and classification report on dashboard

## Academic Correctness Notes
- All analysis grouping uses actual dataset label `placement_status`
- Leakage-prone columns (salary/package/target-like fields) are excluded from analytical correlation
- Dataset is cleaned by dropping duplicate rows before analysis
- Model preprocessing is reused consistently through saved artifacts:
	- feature order
	- missing value fill values
	- categorical encoders

## Tech Stack
- Python
- Flask
- scikit-learn
- pandas
- matplotlib
- seaborn
- SQLite (for user/prediction records)
- HTML/CSS/Bootstrap

## Project Structure
```text
placement-prediction-system/
	app.py
	train_model.py
	placement_dataset.csv
	model/
		model.pkl
	templates/
		base.html
		dashboard.html
		predictor.html
		result.html
		ranking.html
		filter.html
		analysis.html
		login.html
		signup.html
		admin.html
	static/
		css/
		js/
	database/
```

## How to Run
1. Install dependencies
```bash
pip install -r requirements.txt
```

2. Train model (generates `model/model.pkl`)
```bash
python train_model.py
```

3. Start Flask app
```bash
python app.py
```

4. Open in browser
```text
http://127.0.0.1:5000
```

## Main Routes
- `/dashboard` -> visual analytics + metrics
- `/predictor` -> student input form for prediction
- `/predict` -> prediction endpoint
- `/ranking` -> ranked students by probability
- `/filter` -> filtered and ranked results
- `/analysis` -> skill gap analysis
- `/admin` -> admin report view

## Performance and UX
- In-memory caching for dashboard and analysis payloads
- Cached deduplicated dataset reuse
- Pagination for ranking/filter tables
- Structured clean UI with module navigation

## Viva/Presentation Talking Points
- Why leakage matters and how it was removed
- Why real labels should be used for analysis grouping
- Difference between prediction module and analysis module
- Importance of probability + ranking vs only binary prediction
- Interpreting confusion matrix and classification report

## License
For educational and academic use.

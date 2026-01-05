# Credit Card Fraud Detection System

**Author:** Nishanth G

A production-grade ML system for detecting fraudulent credit card transactions. Built with XGBoost, FastAPI, and Next.js.

## The Problem

Credit card fraud causes billions in losses yearly. The challenge is that fraud is extremely rare - only about 0.17% of transactions are fraudulent. This makes it a classic imbalanced classification problem where **accuracy is completely useless as a metric**.

A model that just predicts "not fraud" for everything gets 99.83% accuracy but catches zero actual fraud. Useless.

### Why We Focus on Recall

In fraud detection, the costs are asymmetric:

- **Missing a fraud (False Negative)**: Direct financial loss + customer trust damage + regulatory issues
- **Flagging a legit transaction (False Positive)**: Minor inconvenience, a phone call to verify

So we optimize for **Recall** (how many frauds we catch) while keeping Precision reasonable.

---

## Project Structure

```
credit-card-fraud-detection/
├── backend/                    # FastAPI server
│   ├── app/
│   │   ├── main.py            # App entry point
│   │   ├── routes.py          # API endpoints
│   │   ├── schemas.py         # Pydantic models
│   │   ├── predict.py         # Prediction logic
│   │   └── config.py          # Configuration
│   ├── model/
│   │   ├── fraud_model.pkl    # Trained XGBoost model
│   │   ├── scalers.pkl        # Feature scalers
│   │   └── preprocess.py      # Preprocessing utils
│   └── requirements.txt
│
├── frontend/                   # Next.js dashboard
│   ├── app/
│   │   ├── page.tsx           # Home - prediction form
│   │   └── dashboard/         # Analytics dashboard
│   ├── components/            # React components
│   ├── services/              # API client
│   └── types/                 # TypeScript types
│
├── notebooks/
│   ├── eda.ipynb              # Exploratory analysis
│   ├── training.ipynb         # Model training
│   └── evaluation.ipynb       # Model evaluation
│
└── Dataset/
    └── creditcard.csv         # Training data (~150MB)
```

---

## Quick Start

### Prerequisites

- Python 3.10+
- Node.js 18+
- The creditcard.csv dataset in `Dataset/` folder

### 1. Train the Model

```bash
cd notebooks
jupyter notebook training.ipynb
# Run all cells - this trains the model and saves it to backend/model/
```

### 2. Start the Backend

```bash
cd backend
pip install -r requirements.txt

# Copy env file
cp .env.example .env

# Run the server
uvicorn app.main:app --reload --port 8000
```

API will be at `http://localhost:8000`. Check `http://localhost:8000/docs` for Swagger UI.

### 3. Start the Frontend

```bash
cd frontend
npm install

# Copy env file
cp .env.example .env.local

# Run dev server
npm run dev
```

Frontend will be at `http://localhost:3000`.

---

## API Endpoints

### POST /predict

Predict fraud for a single transaction.

**Request:**

```json
{
  "Time": 406.0,
  "V1": -1.359807,
  "V2": -0.072781,
  "V3": 2.536347,
  ...
  "V28": -0.021053,
  "Amount": 149.62
}
```

**Response:**

```json
{
  "is_fraud": false,
  "fraud_probability": 0.0234,
  "risk_level": "Low"
}
```

### POST /batch-predict

Predict fraud for multiple transactions (up to 1000).

**Request:**

```json
{
  "transactions": [
    { "Time": 406.0, "V1": -1.35, ... },
    { "Time": 472.0, "V1": -2.31, ... }
  ]
}
```

**Response:**

```json
{
  "predictions": [
    { "is_fraud": false, "fraud_probability": 0.02, "risk_level": "Low" },
    { "is_fraud": true, "fraud_probability": 0.87, "risk_level": "High" }
  ],
  "total": 2,
  "fraud_count": 1
}
```

### GET /health

Health check endpoint.

```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_version": "1.0.0"
}
```

---

## Model Details

### Dataset

- 284,807 transactions over 2 days
- 492 frauds (0.172%)
- 30 features: Time, Amount, V1-V28 (PCA transformed)

### Preprocessing

- Time: StandardScaler
- Amount: RobustScaler (handles outliers)
- V1-V28: Already scaled by PCA

### Imbalance Handling

1. **Class weighting**: `scale_pos_weight` in XGBoost
2. **SMOTE**: Synthetic oversampling on training data only (no leakage!)
3. **Threshold tuning**: Default 0.5, adjustable based on business needs

### Models Evaluated

| Model               | Recall | Precision | F1    | ROC-AUC |
| ------------------- | ------ | --------- | ----- | ------- |
| Logistic Regression | ~0.62  | ~0.05     | ~0.09 | ~0.93   |
| Random Forest       | ~0.78  | ~0.85     | ~0.81 | ~0.95   |
| **XGBoost**         | ~0.82  | ~0.87     | ~0.84 | ~0.98   |
| Neural Network      | ~0.80  | ~0.82     | ~0.81 | ~0.97   |

XGBoost selected as production model.

### Risk Levels

- **Low** (< 30%): Transaction appears normal
- **Medium** (30-60%): Worth a second look
- **High** (>= 60%): Likely fraud, investigate

---

## Frontend Features

### Prediction Page (/)

- Transaction input form with all 30 features
- Quick load buttons for sample transactions
- Real-time fraud prediction
- Visual risk indicator

### Dashboard (/dashboard)

- Fraud vs Legitimate distribution chart
- Prediction confidence histogram
- Recent transactions table
- Summary statistics

---

## Configuration

### Backend (.env)

```
HOST=0.0.0.0
PORT=8000
DEBUG=true
MODEL_PATH=model/fraud_model.pkl
FRAUD_THRESHOLD=0.5
CORS_ORIGINS=http://localhost:3000
RATE_LIMIT=100/minute
```

### Frontend (.env.local)

```
NEXT_PUBLIC_API_URL=http://localhost:8000
```

---

## Deployment

### Backend (Render/Railway)

1. Push to GitHub
2. Connect to Render/Railway
3. Set build command: `pip install -r requirements.txt`
4. Set start command: `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
5. Add environment variables

### Frontend (Vercel)

1. Push to GitHub
2. Import to Vercel
3. Set `NEXT_PUBLIC_API_URL` to your backend URL
4. Deploy

---

## Things to Keep in Mind

1. **Never optimize for accuracy** - it's misleading for imbalanced data
2. **SMOTE only on training data** - applying to test/val causes data leakage
3. **Threshold matters** - 0.5 default might not be optimal for your use case
4. **Monitor drift** - fraud patterns change, retrain periodically
5. **False negatives cost more** - tune threshold accordingly

---

## License

MIT

# 🐟 Meen Vazhikatti — மீன் வழிகாட்டி

> **AI-Powered Fish Zone Prediction System for Tamil Nadu Fishermen**

## 🎯 Problem Statement

Small-scale fishermen in Tamil Nadu (Rameswaram, Nagapattinam, Cuddalore, Thoothukudi) waste ₹1,500–₹3,000 per trip on fuel searching for fish blindly. This project uses **NASA satellite ocean data + XGBoost ML** to predict the best fishing zones daily and send **WhatsApp alerts in Tamil** every morning at 4 AM.

## 🏗️ System Architecture

```
┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│  NASA/NOAA   │───▶│  Data Collector   │───▶│  XGBoost ML  │
│  Satellite   │    │  (SST, Chl-a)    │    │  Classifier  │
│  ERDDAP API  │    └──────────────────┘    └──────┬───────┘
└──────────────┘                                   │
                                                   ▼
┌──────────────┐    ┌──────────────────┐    ┌──────────────┐
│  Open-Meteo  │───▶│  FastAPI Backend  │◀──│  SQLite DB   │
│  Weather API │    │  (REST API)      │    │  (ORM)       │
└──────────────┘    └────────┬─────────┘    └──────────────┘
                             │
                    ┌────────┼────────┐
                    ▼        ▼        ▼
              ┌─────────┐ ┌─────┐ ┌────────┐
              │Frontend │ │Docs │ │Twilio  │
              │Dashboard│ │Swagger│ │WhatsApp│
              └─────────┘ └─────┘ └────────┘
```

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| Frontend | HTML + CSS + Vanilla JS |
| Backend | FastAPI + Uvicorn |
| Database | SQLite + SQLAlchemy |
| ML Model | XGBoost + scikit-learn |
| Satellite Data | NOAA ERDDAP (free) |
| Weather | Open-Meteo API (free) |
| WhatsApp | Twilio API |
| AI Agent | Agno + OpenAI GPT-4o-mini |
| Scheduler | APScheduler |

## 🚀 Setup Instructions (Windows)

### 1. Prerequisites
- Python 3.10+ installed
- pip (comes with Python)

### 2. Clone / Download
```bash
cd meen-vazhikatti
```

### 3. One-Click Start
```bash
python run.py
```

This will:
1. Install all dependencies
2. Generate training data
3. Train the XGBoost model
4. Fetch satellite data
5. Start the server at http://localhost:8000

### 4. Manual Setup (Optional)
```bash
pip install -r requirements.txt
python ml/prepare_data.py
python ml/train_model.py
python ml/collect_data.py
uvicorn backend.main:app --reload --port 8000
```

## 🔑 API Keys Setup

### Twilio (for WhatsApp alerts)
1. Sign up at https://www.twilio.com/ (free trial)
2. Go to **Messaging → Try it Out → WhatsApp**
3. Copy credentials to `.env`

### OpenAI (for AI agent, optional)
1. Get key from https://platform.openai.com/
2. Add to `.env` as `OPENAI_API_KEY`

Copy `.env.example` to `.env` and fill in your keys.

## 📡 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| GET | `/` | Frontend dashboard |
| GET | `/api/health` | Health check |
| GET | `/api/predict/all` | Predict all districts |
| GET | `/api/predict/{district}` | Predict one district |
| GET | `/api/ocean/{district}` | Satellite data |
| POST | `/api/fishermen/register` | Register fisherman |
| GET | `/api/fishermen` | List fishermen |
| POST | `/api/alerts/send/{district}` | Send WhatsApp |
| POST | `/api/feedback` | Submit feedback |
| GET | `/api/feedback/stats` | Feedback stats |
| GET | `/api/model/info` | ML model info |
| GET | `/api/stats` | Dashboard stats |
| POST | `/api/agent/chat` | AI assistant |

## 🧠 ML Model Results

- **Algorithm:** XGBoost (300 trees, depth 6)
- **Features:** SST, Chlorophyll, Wind, Waves, Rainfall, Month, Distance, Season
- **Training:** 3000 samples, 80/20 split, 5-fold CV
- **Accuracy:** ~74% (see `ml/model_info.json`)

## 📸 Screenshots

After running, visit http://localhost:8000 to see:
- 🗺️ Live Zone Map with real predictions
- 📊 Analytics Dashboard
- 👥 Fishermen Registration
- 📱 WhatsApp Alert Panel
- 🤖 AI Prediction Engine
- 📈 Feedback & Accuracy

## 🔮 Future Improvements

- Mobile app (React Native)
- Voice alerts in Tamil
- GPS tracking integration
- Deep learning model (LSTM for time-series)
- Multi-state expansion (Kerala, Andhra Pradesh)
- Offline SMS alerts for areas without internet

## 👥 Team

- **Project:** Final Year B.E./B.Tech CSE
- **Framework:** Meen Vazhikatti v1.0
- **License:** MIT

---
*Built with ❤️ for Tamil Nadu fishermen*

from fastapi import FastAPI, Request, Form
from fastapi.templating import Jinja2Templates
from fastapi.staticfiles import StaticFiles
from fastapi.responses import HTMLResponse
import joblib
import re
import pandas as pd
from nltk.corpus import stopwords

app = FastAPI()
templates = Jinja2Templates(directory="templates")

# Load models once at startup
model = joblib.load("model.pkl")
tfidf_vectorizer = joblib.load("tfidf.pkl")
STOPWORDS = set(stopwords.words('english'))

SUSPICIOUS_KEYWORDS = {
    "phishing": {"urgent", "verify", "bank", "account", "password", "login", "confirm", "suspended"},
    "malware": {"click", "download", "attachment", "exe", "zip", "install", "run", "open"},
    "fraud": {"compromised", "hacked", "unauthorized", "reset", "security", "action", "immediately", "expire"}
}

def preprocess_text(text):
    text = text.lower()
    text = re.sub(r'[^a-z\s]', '', text)
    tokens = [t for t in text.split() if t not in STOPWORDS]
    return " ".join(tokens)

def calculate_keyword_risk(text, keywords):
    detected = set()
    words = set(text.split())
    for category_keywords in keywords.values():
        detected.update(words & category_keywords)
    return len(detected), list(detected)

@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})

@app.post("/classify", response_class=HTMLResponse)
async def classify(request: Request, email: str = Form(...)):
    processed = preprocess_text(email)
    risk_score, detected = calculate_keyword_risk(processed, SUSPICIOUS_KEYWORDS)
    
    x_tfidf = tfidf_vectorizer.transform([processed])
    x_tfidf_df = pd.DataFrame(x_tfidf.toarray(), columns=tfidf_vectorizer.get_feature_names_out())
    x_combined = pd.concat([x_tfidf_df, pd.DataFrame({'keyword_risk_score': [risk_score]})], axis=1)
    
    prediction = model.predict(x_combined)[0]
    is_suspicious = prediction == 1 or risk_score >= 2
    
    return templates.TemplateResponse("index.html", {
        "request": request,
        "result": True,
        "is_suspicious": is_suspicious,
        "risk_score": risk_score,
        "keywords": detected,
        "email": email
    })

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)

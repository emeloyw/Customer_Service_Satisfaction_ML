from fastapi import FastAPI
from pydantic import BaseModel
import joblib
import os

# Путь к сохраненной модели
MODEL_PATH = os.path.join('models', 'text_classifier_v1.pkl')

# Определяем схему данных для входящего запроса (Pydantic)
class PredictionRequest(BaseModel):
    text: str

# Определяем схему данных для исходящего ответа
class PredictionResponse(BaseModel):
    category: str

class InferenceService:
    """Сервис для загрузки модели и обработки запросов"""

    def __init__(self):
        self.model = None
        self._load_model()

    def _load_model(self):
        """Загружает модель при инициализации сервиса"""
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Модель не найдена по пути: {MODEL_PATH}. Сначала запустите run_pipeline.py!")
        self.model = joblib.load(MODEL_PATH)
        print("ML-модель успешно загружена для инференса.")

    def predict(self, text: str) -> str:
        """Получает текст и возвращает предсказанную категорию"""
        # .predict ожидает список, поэтому оборачиваем текст
        prediction = self.model.predict([text])[0]
        return prediction

# Инициализация сервиса и FastAPI
app = FastAPI(title="Customer Support Classifier API", version="1.0.0")
service = InferenceService()

@app.post("/predict", response_model=PredictionResponse)
async def predict_category(request: PredictionRequest):
    """
    Конечная точка для классификации запроса клиента.
    """
    category = service.predict(request.text)
    return {"category": category}

@app.get("/")
async def root():
    return {
        "message": "Welcome to the Customer Support Classifier API.",
        "api_status": "Operational",
        "docs_url": "/docs"
    }
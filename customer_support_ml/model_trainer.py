from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report
import joblib


class ModelTrainer:
    """Класс для создания, обучения и оценки ML-модели."""

    def __init__(self):
        # Используем солвер 'lbfgs', который автоматически обрабатывает
        # мультиклассовую классификацию.
        self.model = Pipeline([
            ('tfidf', TfidfVectorizer(max_features=5000, ngram_range=(1, 2))),
            ('clf', LogisticRegression(
                solver='lbfgs',
                # multi_class='auto', <--- Эту строку удаляем!
                random_state=42,
                max_iter=500  # Увеличим итерации, чтобы помочь солверу сойтись
            ))
        ])

    def train(self, X_train, y_train):
        """Обучает модель"""
        print("Начало обучения модели...")
        self.model.fit(X_train, y_train)
        print("Обучение завершено.")

    def evaluate(self, X_test, y_test):
        """Оценивает модель и выводит метрики"""
        y_pred = self.model.predict(X_test)
        print("\n### Отчет по классификации (Classification Report) ###")
        print(classification_report(y_test, y_pred, zero_division=0))
        #  (Показывает Precision, Recall, F1-score)

    def save_model(self, path):
        """Сохраняет обученную модель"""
        joblib.dump(self.model, path)
        print(f"Модель сохранена в {path}")

    def load_model(self, path):
        """Загружает обученную модель"""
        self.model = joblib.load(path)
        print(f"Модель загружена из {path}")

    def predict(self, text_list):
        """Делает предсказание для списка текстов"""
        return self.model.predict(text_list)
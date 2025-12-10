import os
from customer_support_ml.data_processor import DataProcessor
from customer_support_ml.model_trainer import ModelTrainer


DATA_FILE = os.path.join('data', 'Customer_support_data.csv')
MODEL_PATH = os.path.join('models', 'text_classifier_v1.pkl')
TARGET_COLUMN = 'category'  # Мы будем классифицировать по главной категории


def main():
    print(f"--- Запуск ML-пайплайна (Целевая колонка: {TARGET_COLUMN}) ---")

    # Обработка данных
    try:
        data_processor = DataProcessor(DATA_FILE, target_column=TARGET_COLUMN)
        data_processor.load_data()
        data_processor.clean_and_prepare()

        # Разделение данных на обучающую и тестовую выборки
        X_train, X_test, y_train, y_test = data_processor.split_data()

        print(f"\nРазмер обучающей выборки: {len(X_train)}")
        print(f"Размер тестовой выборки: {len(X_test)}")

    except FileNotFoundError:
        print(f"ОШИБКА: Файл не найден по пути {DATA_FILE}. Проверьте путь.")
        return
    except Exception as e:
        print(f"Ошибка при обработке данных: {e}")
        return

    # Обучение модели
    model_trainer = ModelTrainer()
    model_trainer.train(X_train, y_train)

    # Оценка модели
    model_trainer.evaluate(X_test, y_test)

    # Сохранение модели
    os.makedirs('models', exist_ok=True)
    model_trainer.save_model(MODEL_PATH)

    print("\n--- Пайплайн успешно завершен ---")

    # Демонстрация предсказания
    sample_texts = [
        "My order 12345 is still showing as pending shipment, please check the status.",
        "I need to return this item because it is damaged."
    ]
    predictions = model_trainer.predict(sample_texts)

    print("\n--- Демонстрация предсказания ---")
    for text, pred in zip(sample_texts, predictions):
        print(f"Текст: '{text[:50]}...' -> Предсказано: {pred}")


if __name__ == "__main__":
    # Убедитесь, что вы установили все необходимые библиотеки
    # pip install pandas scikit-learn joblib
    main()
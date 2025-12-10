import pandas as pd
from sklearn.model_selection import train_test_split


class DataProcessor:
    """Класс для обработки, очистки и разделения данных"""

    def __init__(self, file_path, target_column='category'):
        self.file_path = file_path
        self.target_column = target_column
        self.df = None

    def load_data(self):
        self.df = pd.read_csv(self.file_path)
        print(f"Данные загружены. Размер: {self.df.shape}")

    def clean_and_prepare(self):
        """
        Очищает данные:
        1 Удаляет строки, где нет отзыва ('Customer Remarks') ИЛИ нет категории.
        2 Удаляет лишние столбцы.
        """
        if self.df is None:
            raise ValueError("Данные не загружены. Сначала вызовите load_data().")

        # Заполняем NaN в 'Customer Remarks' пустой строкой, затем удаляем
        # строки, где и Remarks, и target_column пустые.
        self.df.dropna(subset=['Customer Remarks', self.target_column], inplace=True)

        # Очистка текста (например, приведение к нижнему регистру)
        self.df['text'] = self.df['Customer Remarks'].astype(str).str.lower().str.strip()

        print(f"После очистки (удалены NaN): {self.df.shape}")

    def split_data(self, test_size=0.2, random_state=42):
        """Разделяет очищенные данные на обучающую и тестовую выборк."""
        if self.df is None or 'text' not in self.df.columns:
            raise ValueError("Данные не подготовлены. Сначала вызовите clean_and_prepare().")

        X = self.df['text']
        y = self.df[self.target_column]

        return train_test_split(X, y, test_size=test_size, random_state=random_state, stratify=y)
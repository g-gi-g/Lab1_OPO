"""
Linear Discrimination with SVM
Класифікація напрямку зміни курсу GBP/USD за допомогою SVM
"""

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, roc_curve, auc, confusion_matrix
import datetime
import requests
from bs4 import BeautifulSoup
import time
import warnings
warnings.filterwarnings('ignore')

# Налаштування для української локалізації
plt.rcParams['font.family'] = 'DejaVu Sans'
sns.set_style("whitegrid")


class CustomSVM:
    """
    Власна реалізація простого SVM класифікатора з використанням градієнтного спуску
    """
    def __init__(self, learning_rate=0.01, lambda_param=0.01, n_iters=1000):
        self.learning_rate = learning_rate
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None
    
    def fit(self, X, y):
        """
        Навчання SVM класифікатора
        """
        n_samples, n_features = X.shape
        
        # Перетворення міток на -1 та 1
        y_ = np.where(y <= 0, -1, 1)
        
        # Ініціалізація ваг
        self.w = np.zeros(n_features)
        self.b = 0
        
        # Градієнтний спуск
        for _ in range(self.n_iters):
            for idx, x_i in enumerate(X):
                condition = y_[idx] * (np.dot(x_i, self.w) - self.b) >= 1
                
                if condition:
                    self.w -= self.learning_rate * (2 * self.lambda_param * self.w)
                else:
                    self.w -= self.learning_rate * (2 * self.lambda_param * self.w - np.dot(x_i, y_[idx]))
                    self.b -= self.learning_rate * y_[idx]
    
    def predict(self, X):
        """
        Прогнозування
        """
        linear_output = np.dot(X, self.w) - self.b
        return np.sign(linear_output)
    
    def decision_function(self, X):
        """
        Відстань до гіперплощини (для ROC кривої)
        """
        return np.dot(X, self.w) - self.b


def normalize_dataframe_columns(df):
    """
    Нормалізація назв колонок DataFrame до стандартного формату
    """
    # Створюємо копію для безпеки
    df = df.copy()
    
    # Словник для перейменування колонок (різні варіанти назв)
    column_mapping = {}
    
    for col in df.columns:
        col_lower = str(col).lower().strip()
        
        # Визначення типу колонки за назвою
        if 'close' in col_lower or 'price' in col_lower or 'last' in col_lower:
            if 'Close' not in column_mapping.values():
                column_mapping[col] = 'Close'
        elif 'open' in col_lower:
            if 'Open' not in column_mapping.values():
                column_mapping[col] = 'Open'
        elif 'high' in col_lower or 'max' in col_lower:
            if 'High' not in column_mapping.values():
                column_mapping[col] = 'High'
        elif 'low' in col_lower or 'min' in col_lower:
            if 'Low' not in column_mapping.values():
                column_mapping[col] = 'Low'
        elif 'vol' in col_lower or 'volume' in col_lower:
            if 'Volume' not in column_mapping.values():
                column_mapping[col] = 'Volume'
        elif 'date' in col_lower or 'time' in col_lower:
            # Дата зазвичай вже є індексом, але на всякий випадок
            if 'Date' not in column_mapping.values():
                column_mapping[col] = 'Date'
    
    # Застосувати перейменування
    df = df.rename(columns=column_mapping)
    
    # Якщо Date є колонкою, зробити її індексом
    if 'Date' in df.columns:
        df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
        df = df.set_index('Date')
    
    # Перевірка наявності необхідних колонок
    required_cols = ['Open', 'High', 'Low', 'Close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    
    if missing_cols:
        # Якщо є тільки Close, створити інші колонки
        if 'Close' in df.columns:
            if 'Open' not in df.columns:
                df['Open'] = df['Close'].shift(1).fillna(df['Close'])
            if 'High' not in df.columns:
                df['High'] = df[['Open', 'Close']].max(axis=1) * 1.001
            if 'Low' not in df.columns:
                df['Low'] = df[['Open', 'Close']].min(axis=1) * 0.999
        else:
            # Якщо немає навіть Close, спробувати знайти першу числову колонку
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            if len(numeric_cols) > 0:
                df['Close'] = df[numeric_cols[0]]
                df['Open'] = df['Close'].shift(1).fillna(df['Close'])
                df['High'] = df[['Open', 'Close']].max(axis=1) * 1.001
                df['Low'] = df[['Open', 'Close']].min(axis=1) * 0.999
    
    # Додати Volume якщо відсутній
    if 'Volume' not in df.columns:
        df['Volume'] = 1000000  # Значення за замовчуванням
    
    # Видалити рядки з NaN в Close
    df = df.dropna(subset=['Close'])
    
    # Переконатися, що індекс - це дати
    if not isinstance(df.index, pd.DatetimeIndex):
        try:
            df.index = pd.to_datetime(df.index, errors='coerce')
        except:
            pass
    
    # Сортувати за датою (від старого до нового)
    df = df.sort_index()
    
    return df


def process_investing_dataframe(df):
    """
    Обробка DataFrame з investing.com до стандартного формату
    """
    # Використати загальну функцію нормалізації
    return normalize_dataframe_columns(df)


def load_from_investing_com(period="2y"):
    """
    Завантаження даних GBP/USD з investing.com через їх API
    """
    print("Спроба завантажити дані з investing.com...")
    
    # Метод 1: Спробувати завантажити через пряме читання HTML таблиці
    try:
        print("Метод 1: Пряме читання HTML таблиці...")
        url = "https://www.investing.com/currencies/gbp-usd-historical-data"
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        # Спробувати знайти таблицю в HTML
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', {'id': 'curr_table'}) or soup.find('table', class_='genTbl')
        
        if table:
            df = pd.read_html(str(table))[0]
            # Обробка даних (буде виконано нижче)
            if len(df) > 100:
                # Обробка даних
                if 'Date' in df.columns:
                    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')
                    df = df.set_index('Date')
                df = df.sort_index()
                df = process_investing_dataframe(df)
                if len(df) > 100:
                    print(f"Успішно завантажено {len(df)} записів з investing.com (метод 1)")
                    return df
    except Exception as e:
        print(f"Метод 1 не вдався: {str(e)}")
    
    # Метод 2: Використання API endpoint
    
    # Визначення дат для періоду
    end_date = datetime.datetime.now()
    if period == "2y":
        start_date = end_date - datetime.timedelta(days=730)
    elif period == "1y":
        start_date = end_date - datetime.timedelta(days=365)
    elif period == "6mo":
        start_date = end_date - datetime.timedelta(days=180)
    else:
        start_date = end_date - datetime.timedelta(days=730)
    
    # Форматування дат для API
    start_date_str = start_date.strftime("%d/%m/%Y")
    end_date_str = end_date.strftime("%d/%m/%Y")
    
    # Investing.com API endpoint для експорту даних
    # ID для GBP/USD на investing.com: 2
    url = "https://www.investing.com/instruments/HistoricalDataAjax"
    
    headers = {
        'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36',
        'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,image/webp,*/*;q=0.8',
        'Accept-Language': 'en-US,en;q=0.5',
        'Accept-Encoding': 'gzip, deflate',
        'Connection': 'keep-alive',
        'Upgrade-Insecure-Requests': '1',
    }
    
    session = requests.Session()
    session.headers.update(headers)
    
    # Параметри для запиту
    data = {
        'curr_id': '2',  # ID для GBP/USD
        'smlID': '2',
        'header': 'GBP/USD Historical Data',
        'st_date': start_date_str,
        'end_date': end_date_str,
        'interval_sec': 'Daily',
        'sort_col': 'date',
        'sort_ord': 'DESC',
        'action': 'historical_data'
    }
    
    try:
        # Спочатку отримати основну сторінку для cookies
        main_url = 'https://www.investing.com/currencies/gbp-usd-historical-data'
        session.get(main_url, timeout=30)
        time.sleep(1)  # Невелика затримка
        
        # Тепер зробити POST запит
        response = session.post(url, data=data, timeout=30)
        response.raise_for_status()
        
        # Парсинг HTML таблиці
        soup = BeautifulSoup(response.text, 'html.parser')
        table = soup.find('table', {'id': 'curr_table'})
        
        if table is None:
            # Спробувати знайти будь-яку таблицю
            table = soup.find('table')
        
        if table is None:
            raise ValueError("Не знайдено таблицю з даними")
        
        # Читання таблиці в pandas
        df = pd.read_html(str(table))[0]
        
        # Обробка даних
        df = process_investing_dataframe(df)
        
        # Перевірка кількості даних
        if len(df) < 100:
            raise ValueError(f"Завантажено замало даних: {len(df)} записів")
        
        print(f"Успішно завантажено {len(df)} записів з investing.com (метод 2)")
        return df[['Open', 'High', 'Low', 'Close', 'Volume']]
        
    except Exception as e:
        print(f"Помилка при завантаженні з investing.com: {str(e)}")
        raise


def load_gbp_usd_data(period="2y"):
    """
    Завантаження даних GBP/USD з різних джерел
    """
    import os
    
    print("Завантаження даних GBP/USD...")
    
    # Спочатку спробувати завантажити з локального CSV файлу, якщо він існує
    csv_files = ["gbpusd_data.csv", "data.csv", "GBPUSD.csv"]
    for csv_file in csv_files:
        if os.path.exists(csv_file):
            try:
                print(f"Знайдено локальний файл: {csv_file}")
                # Спробувати завантажити з різними параметрами
                try:
                    # Спочатку спробувати з індексом
                    data = pd.read_csv(csv_file, index_col=0, parse_dates=True)
                except:
                    # Якщо не вдалося, спробувати без індексу
                    data = pd.read_csv(csv_file, parse_dates=True)
                
                # Нормалізувати назви колонок
                data = normalize_dataframe_columns(data)
                
                if not data.empty and len(data) > 100:
                    print(f"Успішно завантажено {len(data)} записів з {csv_file}")
                    print(f"Колонки у файлі: {list(data.columns)}")
                    return data
            except Exception as e:
                print(f"Помилка при читанні {csv_file}: {str(e)}")
                import traceback
                traceback.print_exc()
                continue
    
    # Спробувати завантажити з investing.com
    try:
        data = load_from_investing_com(period=period)
        if not data.empty and len(data) > 100:
            return data
    except Exception as e:
        print(f"Не вдалося завантажити з investing.com: {str(e)}")
    
    # Список можливих символів тикерів для спроби (Yahoo Finance)
    ticker_symbols = [
        "GBPUSD=X",
        "GBPUSD",
        "^GBPUSD",
        "GBP=X"
    ]
    
    # Спробувати різні символи тикерів з Yahoo Finance
    for symbol in ticker_symbols:
        try:
            print(f"Спроба завантажити дані з символом: {symbol}")
            ticker = yf.Ticker(symbol)
            data = ticker.history(period=period)
            
            if not data.empty and len(data) > 100:
                print(f"Успішно завантажено {len(data)} записів з символом: {symbol}")
                return data
        except Exception as e:
            print(f"Помилка при завантаженні {symbol}: {str(e)}")
            continue
    
    # Якщо не вдалося завантажити дані
    print("\n" + "="*60)
    print("ІНСТРУКЦІЯ З ЗАВАНТАЖЕННЯ ДАНИХ")
    print("="*60)
    print("\nНе вдалося автоматично завантажити дані з інтернет-джерел.")
    print("\nВаріант 1: Завантажте дані вручну з investing.com")
    print("  1. Відкрийте: https://www.investing.com/currencies/gbp-usd-historical-data")
    print("  2. Налаштуйте період (рекомендовано: 2 роки)")
    print("  3. Натисніть кнопку 'Download Data' або 'Експортувати'")
    print("  4. Збережіть файл як 'gbpusd_data.csv' у директорію проекту")
    print("  5. Запустіть програму знову")
    print("\nВаріант 2: Використайте інші джерела")
    print("  - Yahoo Finance: https://finance.yahoo.com/quote/GBPUSD%3DX/history")
    print("  - Alpha Vantage: https://www.alphavantage.co/")
    print("  - Будь-яке інше джерело з історичними даними GBP/USD")
    print("\nФормат CSV файлу повинен містити колонки:")
    print("  - Date (дата як індекс)")
    print("  - Open, High, Low, Close (ціни)")
    print("  - Volume (обсяг, опціонально)")
    print("\nПідтримувані назви файлів: gbpusd_data.csv, data.csv, GBPUSD.csv")
    print("="*60)
    
    raise ValueError(
        "Не вдалося завантажити дані GBP/USD з жодного джерела.\n"
        "Будь ласка, завантажте дані вручну згідно з інструкцією вище."
    )


def prepare_features(data):
    """
    Підготовка ознак та цільової змінної
    """
    df = data.copy()
    
    # Перевірка наявності необхідних колонок
    required_cols = ['Open', 'High', 'Low', 'Close']
    missing_cols = [col for col in required_cols if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Відсутні необхідні колонки: {missing_cols}")
    
    # Переконатися, що дані числові
    for col in required_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    # Видалити рядки з NaN в основних колонках
    df = df.dropna(subset=required_cols)
    
    # Обчислення технічних індикаторів з min_periods=1, щоб не втрачати дані
    df['Returns'] = df['Close'].pct_change().fillna(0)
    df['SMA_5'] = df['Close'].rolling(window=5, min_periods=1).mean()
    df['SMA_10'] = df['Close'].rolling(window=10, min_periods=1).mean()
    df['SMA_20'] = df['Close'].rolling(window=20, min_periods=1).mean()
    df['Volatility'] = df['Returns'].rolling(window=10, min_periods=1).std().fillna(0)
    df['High_Low_Ratio'] = df['High'] / df['Low']
    
    # Обробка Volume
    if 'Volume' in df.columns:
        df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(1000000)
        df['Volume_Change'] = df['Volume'].pct_change().fillna(0)
    else:
        df['Volume'] = 1000000
        df['Volume_Change'] = 0
    
    # Цільова змінна: напрямок зміни (1 - вгору, 0 - вниз)
    df['Target'] = (df['Close'] > df['Close'].shift(1)).astype(int)
    df['Target'] = df['Target'].fillna(0)  # Перший рядок матиме 0
    
    # Вибір ознак
    features = ['Returns', 'SMA_5', 'SMA_10', 'SMA_20', 'Volatility', 
                'High_Low_Ratio', 'Volume_Change']
    
    # Перевірка на наявність NaN (має бути мінімум після fillna)
    # Видалити рядки тільки якщо є критичні NaN
    df = df.dropna(subset=['Close', 'High', 'Low', 'Open'])
    
    # Додаткова перевірка: якщо все ще порожньо, спробувати заповнити NaN
    if len(df) == 0:
        # Заповнити NaN для rolling індикаторів першими доступними значеннями
        df = data.copy()
        for col in required_cols:
            df[col] = pd.to_numeric(df[col], errors='coerce')
        df = df.dropna(subset=required_cols)
        
        df['Returns'] = df['Close'].pct_change().fillna(0)
        df['SMA_5'] = df['Close'].rolling(window=5, min_periods=1).mean()
        df['SMA_10'] = df['Close'].rolling(window=10, min_periods=1).mean()
        df['SMA_20'] = df['Close'].rolling(window=20, min_periods=1).mean()
        df['Volatility'] = df['Returns'].rolling(window=10, min_periods=1).std().fillna(0)
        df['High_Low_Ratio'] = df['High'] / df['Low']
        
        if 'Volume' in df.columns:
            df['Volume'] = pd.to_numeric(df['Volume'], errors='coerce').fillna(1000000)
            df['Volume_Change'] = df['Volume'].pct_change().fillna(0)
        else:
            df['Volume'] = 1000000
            df['Volume_Change'] = 0
        
        df['Target'] = (df['Close'] > df['Close'].shift(1)).astype(int)
        df['Target'] = df['Target'].fillna(0)  # Перший рядок матиме 0
        
        # Заповнити залишкові NaN в ознаках
        for feature in features:
            if feature in df.columns:
                df[feature] = df[feature].fillna(df[feature].median() if df[feature].dtype != 'object' else 0)
        
        # Видалити рядки де все ще є NaN в ознаках
        df = df.dropna(subset=features)
    
    if len(df) == 0:
        raise ValueError("Після обробки не залишилося жодного зразка. Перевірте формат даних.")
    
    # Вибір ознак
    X = df[features].values
    y = df['Target'].values
    
    print(f"Після обробки залишилося {len(df)} зразків")
    
    return X, y, df


def visualize_data_distribution(df):
    """
    Візуалізація розподілу даних
    """
    print("\nСтворення візуалізацій розподілу даних...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # 1. Розподіл цільової змінної
    target_counts = df['Target'].value_counts()
    axes[0, 0].bar(['Вниз (0)', 'Вгору (1)'], target_counts.values, 
                   color=['red', 'green'], alpha=0.7)
    axes[0, 0].set_title('Розподіл напрямків зміни курсу', fontsize=14, fontweight='bold')
    axes[0, 0].set_ylabel('Кількість')
    axes[0, 0].grid(True, alpha=0.3)
    
    # 2. Історичний графік курсу
    axes[0, 1].plot(df.index, df['Close'], linewidth=1.5, color='blue')
    axes[0, 1].set_title('Історичний курс GBP/USD', fontsize=14, fontweight='bold')
    axes[0, 1].set_xlabel('Дата')
    axes[0, 1].set_ylabel('Курс')
    axes[0, 1].grid(True, alpha=0.3)
    plt.setp(axes[0, 1].xaxis.get_majorticklabels(), rotation=45)
    
    # 3. Розподіл доходності
    axes[1, 0].hist(df['Returns'].dropna(), bins=50, color='skyblue', edgecolor='black', alpha=0.7)
    axes[1, 0].set_title('Розподіл щоденної доходності', fontsize=14, fontweight='bold')
    axes[1, 0].set_xlabel('Доходність')
    axes[1, 0].set_ylabel('Частота')
    axes[1, 0].axvline(x=0, color='red', linestyle='--', linewidth=2)
    axes[1, 0].grid(True, alpha=0.3)
    
    # 4. Кореляційна матриця
    features = ['Returns', 'SMA_5', 'SMA_10', 'SMA_20', 'Volatility', 
                'High_Low_Ratio', 'Volume_Change', 'Target']
    corr_matrix = df[features].corr()
    sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', 
                center=0, ax=axes[1, 1], square=True)
    axes[1, 1].set_title('Кореляційна матриця ознак', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('data_distribution.png', dpi=300, bbox_inches='tight')
    print("Візуалізація збережена у файл 'data_distribution.png'")
    plt.close()


def train_and_evaluate_custom_svm(X_train, X_test, y_train, y_test, scaler):
    """
    Навчання та оцінка власного SVM класифікатора
    """
    print("\n" + "="*60)
    print("ВЛАСНИЙ SVM КЛАСИФІКАТОР")
    print("="*60)
    
    # Нормалізація даних
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Навчання
    custom_svm = CustomSVM(learning_rate=0.001, lambda_param=0.01, n_iters=5000)
    print("Навчання власного SVM класифікатора...")
    custom_svm.fit(X_train_scaled, y_train)
    
    # Прогнозування
    y_pred = custom_svm.predict(X_test_scaled)
    y_pred = np.where(y_pred == -1, 0, 1)  # Перетворення назад до 0/1
    
    # Оцінка точності
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nТочність класифікації: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Звіт класифікації
    print("\nЗвіт класифікації:")
    print(classification_report(y_test, y_pred, target_names=['Вниз', 'Вгору']))
    
    # Матриця плутанини
    cm = confusion_matrix(y_test, y_pred)
    print("\nМатриця плутанини:")
    print(cm)
    
    # Decision function для ROC
    y_scores = custom_svm.decision_function(X_test_scaled)
    
    return custom_svm, y_pred, y_scores, accuracy


def train_and_evaluate_sklearn_svm(X_train, X_test, y_train, y_test, scaler):
    """
    Навчання та оцінка готового SVM класифікатора з scikit-learn
    """
    print("\n" + "="*60)
    print("ГОТОВИЙ SVM КЛАСИФІКАТОР (scikit-learn)")
    print("="*60)
    
    # Нормалізація даних
    X_train_scaled = scaler.transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Навчання
    sklearn_svm = SVC(kernel='linear', probability=True, random_state=42)
    print("Навчання готового SVM класифікатора...")
    sklearn_svm.fit(X_train_scaled, y_train)
    
    # Прогнозування
    y_pred = sklearn_svm.predict(X_test_scaled)
    
    # Оцінка точності
    accuracy = accuracy_score(y_test, y_pred)
    print(f"\nТочність класифікації: {accuracy:.4f} ({accuracy*100:.2f}%)")
    
    # Звіт класифікації
    print("\nЗвіт класифікації:")
    print(classification_report(y_test, y_pred, target_names=['Вниз', 'Вгору']))
    
    # Матриця плутанини
    cm = confusion_matrix(y_test, y_pred)
    print("\nМатриця плутанини:")
    print(cm)
    
    # Ймовірності для ROC
    y_scores = sklearn_svm.predict_proba(X_test_scaled)[:, 1]
    
    return sklearn_svm, y_pred, y_scores, accuracy


def plot_roc_curves(y_test, custom_scores, sklearn_scores):
    """
    Побудова ROC кривих та розрахунок AUC
    """
    print("\n" + "="*60)
    print("ROC КРИВІ ТА AUC")
    print("="*60)
    
    # Обчислення ROC для власного класифікатора
    # Нормалізуємо scores до діапазону [0, 1]
    custom_scores_norm = (custom_scores - custom_scores.min()) / (custom_scores.max() - custom_scores.min() + 1e-10)
    fpr_custom, tpr_custom, _ = roc_curve(y_test, custom_scores_norm)
    auc_custom = auc(fpr_custom, tpr_custom)
    
    # Обчислення ROC для готового класифікатора
    fpr_sklearn, tpr_sklearn, _ = roc_curve(y_test, sklearn_scores)
    auc_sklearn = auc(fpr_sklearn, tpr_sklearn)
    
    print(f"\nAUC (Власний SVM): {auc_custom:.4f}")
    print(f"AUC (Готовий SVM): {auc_sklearn:.4f}")
    
    # Побудова графіків
    plt.figure(figsize=(12, 8))
    
    plt.subplot(1, 2, 1)
    plt.plot(fpr_custom, tpr_custom, color='blue', lw=2, 
             label=f'Власний SVM (AUC = {auc_custom:.4f})')
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Випадковий класифікатор')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Частота хибнопозитивних (FPR)', fontsize=12)
    plt.ylabel('Частота істиннопозитивних (TPR)', fontsize=12)
    plt.title('ROC крива - Власний SVM', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.subplot(1, 2, 2)
    plt.plot(fpr_sklearn, tpr_sklearn, color='green', lw=2, 
             label=f'Готовий SVM (AUC = {auc_sklearn:.4f})')
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Випадковий класифікатор')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Частота хибнопозитивних (FPR)', fontsize=12)
    plt.ylabel('Частота істиннопозитивних (TPR)', fontsize=12)
    plt.title('ROC крива - Готовий SVM (scikit-learn)', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('roc_curves.png', dpi=300, bbox_inches='tight')
    print("\nROC криві збережено у файл 'roc_curves.png'")
    plt.close()
    
    # Порівняльний графік
    plt.figure(figsize=(10, 8))
    plt.plot(fpr_custom, tpr_custom, color='blue', lw=2, 
             label=f'Власний SVM (AUC = {auc_custom:.4f})')
    plt.plot(fpr_sklearn, tpr_sklearn, color='green', lw=2, 
             label=f'Готовий SVM (AUC = {auc_sklearn:.4f})')
    plt.plot([0, 1], [0, 1], color='red', lw=2, linestyle='--', label='Випадковий класифікатор')
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel('Частота хибнопозитивних (FPR)', fontsize=12)
    plt.ylabel('Частота істиннопозитивних (TPR)', fontsize=12)
    plt.title('Порівняння ROC кривих', fontsize=14, fontweight='bold')
    plt.legend(loc="lower right", fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.savefig('roc_comparison.png', dpi=300, bbox_inches='tight')
    print("Порівняльний графік ROC збережено у файл 'roc_comparison.png'")
    plt.close()
    
    return auc_custom, auc_sklearn


def main():
    """
    Головна функція
    """
    print("="*60)
    print("КЛАСИФІКАЦІЯ НАПРЯМКУ ЗМІНИ GBP/USD З ВИКОРИСТАННЯМ SVM")
    print("="*60)
    
    # 1. Завантаження даних
    data = load_gbp_usd_data(period="2y")
    
    # 2. Підготовка ознак
    X, y, df = prepare_features(data)
    print(f"\nПідготовлено {len(X)} зразків з {X.shape[1]} ознаками")
    print(f"Розподіл класів: {np.bincount(y)}")
    
    # 3. Розділення на навчальну та тестову вибірки
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    # Нормалізація даних
    scaler = StandardScaler()
    scaler.fit(X_train)
    
    # 4. Візуалізація розподілу даних
    visualize_data_distribution(df)
    
    # 5. Навчання та оцінка власного SVM
    custom_svm, custom_pred, custom_scores, custom_acc = train_and_evaluate_custom_svm(
        X_train, X_test, y_train, y_test, scaler
    )
    
    # 6. Навчання та оцінка готового SVM
    sklearn_svm, sklearn_pred, sklearn_scores, sklearn_acc = train_and_evaluate_sklearn_svm(
        X_train, X_test, y_train, y_test, scaler
    )
    
    # 7. Побудова ROC кривих
    auc_custom, auc_sklearn = plot_roc_curves(y_test, custom_scores, sklearn_scores)
    
    # 8. Підсумок
    print("\n" + "="*60)
    print("ПІДСУМОК РЕЗУЛЬТАТІВ")
    print("="*60)
    print(f"Власний SVM:")
    print(f"  - Точність: {custom_acc:.4f} ({custom_acc*100:.2f}%)")
    print(f"  - AUC: {auc_custom:.4f}")
    print(f"\nГотовий SVM (scikit-learn):")
    print(f"  - Точність: {sklearn_acc:.4f} ({sklearn_acc*100:.2f}%)")
    print(f"  - AUC: {auc_sklearn:.4f}")
    print("\n" + "="*60)
    print("Всі результати збережено у файли:")
    print("  - data_distribution.png")
    print("  - roc_curves.png")
    print("  - roc_comparison.png")
    print("="*60)


if __name__ == "__main__":
    main()


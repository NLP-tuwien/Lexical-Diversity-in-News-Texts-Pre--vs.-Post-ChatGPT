import pandas as pd
import re
from nltk.corpus import stopwords

def preprocess_post(text: str) -> str:
    '''
    input:
    - text -> str, wich contains the information about teh text you want to filter.

    output:
    - text -> str, with the text in lowercase, filtered without URLs, @users, special characters or unnecessary blank spaces and stopwords.
    '''

    text = str(text)
    
    # 1. text to lowercase
    text = text.lower()

    # 2. delete URLs
    text = re.sub(r'http\S+|www\S+|https\S+', '', text, flags=re.MULTILINE)

    # 3. delete @users
    text = re.sub(r'@\w+', '', text)

    # 4. errase special characters
    text = re.sub(r'[^a-zA-Z\s]', '', text)

    # 5. errase unnecesary blank spaces
    text = re.sub(r'\s+', ' ', text).strip()

    # 6. filter stopwords
    stop_words = set(stopwords.words('english'))  
    text = ' '.join([word for word in text.split() if word not in stop_words])

    return text

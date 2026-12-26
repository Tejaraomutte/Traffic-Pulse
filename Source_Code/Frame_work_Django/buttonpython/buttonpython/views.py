from django.shortcuts import render
from django.http import HttpResponse

from nltk.corpus import stopwords
from nltk import word_tokenize

from geopy.geocoders import Nominatim

from datetime import date
from datetime import datetime

import datetime as dt
from time import sleep

import pandas as pd
import numpy as np

import time
import csv
import os
import re
import string
import pytz
import json
from pathlib import Path


# ---------------------------------------------------------
# Geocoder
# ---------------------------------------------------------

locator = Nominatim(user_agent="traffic_detection_project")


# ---------------------------------------------------------
# Home Page
# ---------------------------------------------------------

def index(request):
    return render(request, 'home.html')


# ---------------------------------------------------------
# Output
# ---------------------------------------------------------

def _render_saved_predictions(request, reason):
    saved_csv = Path(__file__).resolve().parent.parent / "tweet_final.csv"
    if not saved_csv.is_file():
        return HttpResponse(
            "TensorFlow could not load the prediction model, and no saved "
            "predictions were found. " + reason,
            status=503
        )

    data = pd.read_csv(saved_csv)
    context = {
        'd': json.loads(data.to_json(orient='records')),
        'notice': (
            "Showing saved predictions from tweet_final.csv; new predictions "
            "could not be generated because TensorFlow failed to load. " + reason
        ),
    }
    return render(request, 'table.html', context)


def output(request):

    try:
        import tensorflow as tf
        from tensorflow.keras.preprocessing.text import Tokenizer
        from tensorflow.keras.preprocessing.sequence import pad_sequences

        model = tf.keras.models.load_model(
            Path(__file__).resolve().parent.parent / "model.h5"
        )
    except (ImportError, OSError) as exc:
        return _render_saved_predictions(request, str(exc))

    # -----------------------------------------------------
    # NO TWITTER/X API REQUIRED
    # -----------------------------------------------------
    #
    # This version uses the existing:
    #
    # tweet_collected.csv
    #
    # included with the project.
    #
    # Therefore no API keys are required.
    # -----------------------------------------------------

    csv_file = "tweet_collected.csv"

    # -----------------------------------------------------
    # Check whether CSV exists
    # -----------------------------------------------------

    if not os.path.exists(csv_file):

        return HttpResponse(
            "tweet_collected.csv was not found. "
            "Please make sure the CSV file is inside the "
            "buttonpython folder."
        )

    # -----------------------------------------------------
    # Read existing tweets
    # -----------------------------------------------------

    try:

        pre = pd.read_csv(csv_file)

    except Exception as e:

        return HttpResponse(
            "Error reading tweet_collected.csv: " + str(e)
        )

    # -----------------------------------------------------
    # Check CSV columns
    # -----------------------------------------------------

    expected_columns = [
        'Sl_No',
        'Date',
        'Time_Ny_Now',
        'Tweet_created_at_time_NY',
        'Tweet_created_at_time_IN',
        'ID',
        'Location',
        'Tweet'
    ]

    # If the CSV doesn't have the expected headers,
    # assign the original project's column names.

    if len(pre.columns) == 8:

        pre.columns = expected_columns

    # -----------------------------------------------------
    # Remove duplicate tweets
    # -----------------------------------------------------

    pre = pre.drop_duplicates()

    # -----------------------------------------------------
    # Text preprocessing
    # -----------------------------------------------------

    num_words = 20000

    # -----------------------------------------------------
    # Remove emoji
    # -----------------------------------------------------

    def remove_emoji(text):

        emoji_pattern = re.compile(
            "["
            u"\U0001F600-\U0001F64F"
            u"\U0001F300-\U0001F5FF"
            u"\U0001F680-\U0001F6FF"
            u"\U0001F1E0-\U0001F1FF"
            u"\U00002702-\U000027B0"
            u"\U000024C2-\U0001F251"
            "]+",
            flags=re.UNICODE
        )

        return emoji_pattern.sub(
            r'',
            str(text)
        )

    # -----------------------------------------------------
    # Remove punctuation
    # -----------------------------------------------------

    def remove_punct(text):

        return re.sub(
            '[' + string.punctuation + ']',
            '',
            str(text)
        )

    # -----------------------------------------------------
    # Remove URLs
    # -----------------------------------------------------

    def remove_url(text):

        url_pattern = re.compile(
            r'http[s]?://(?:[a-zA-Z]|[0-9]|[$-_@.&+]|'
            r'[!*\(\),]|(?:%[0-9a-fA-F][0-9a-fA-F]))+'
        )

        return url_pattern.sub(
            r'',
            str(text)
        )

    # -----------------------------------------------------
    # Convert tokens to lowercase
    # -----------------------------------------------------

    def lower_token(tokens):

        return [
            w.lower()
            for w in tokens
        ]

    # -----------------------------------------------------
    # Stop words
    # -----------------------------------------------------

    stoplist = stopwords.words('english')

    def removeStopWords(tokens):

        return [
            word
            for word in tokens
            if word not in stoplist
            and word.isalpha()
        ]

    # -----------------------------------------------------
    # Make sure Tweet column exists
    # -----------------------------------------------------

    if 'Tweet' not in pre.columns:

        return HttpResponse(
            "The CSV file does not contain a Tweet column."
        )

    # -----------------------------------------------------
    # Create Text column
    # -----------------------------------------------------

    pre['Text'] = pre['Tweet'].fillna('').apply(
        remove_emoji
    )

    pre['Text'] = pre['Text'].apply(
        remove_url
    )

    pre['Text'] = pre['Text'].apply(
        remove_punct
    )

    # -----------------------------------------------------
    # Tokenization
    # -----------------------------------------------------

    tokens_pre = [
        word_tokenize(sen)
        for sen in pre['Text']
    ]

    lower_tokens_pre = [
        lower_token(token)
        for token in tokens_pre
    ]

    filtered_words_pre = [
        removeStopWords(tokens)
        for tokens in lower_tokens_pre
    ]

    pre['Text'] = [
        ' '.join(tokens)
        for tokens in filtered_words_pre
    ]

    # -----------------------------------------------------
    # Create tokenizer
    # -----------------------------------------------------

    tokenizer = Tokenizer(
        num_words=num_words,
        oov_token="unk"
    )

    tokenizer.fit_on_texts(
        pre['Text'].tolist()
    )

    # -----------------------------------------------------
    # Convert text to sequences
    # -----------------------------------------------------

    sequences = tokenizer.texts_to_sequences(
    pre['Text'].tolist()
    )

    x_test = pad_sequences(
        sequences,
        padding='post',
        maxlen=30
    )
    
    # -----------------------------------------------------
    # Prediction
    # -----------------------------------------------------

    try:

        y_pred = model.predict(
            x_test,
            verbose=0
        )

        ans = y_pred.argmax(
            axis=1
        )

    except Exception as e:

        return HttpResponse(
            "Model prediction error: " + str(e)
        )

    # -----------------------------------------------------
    # Add prediction
    # -----------------------------------------------------

    pre['Prediction'] = ans

    # -----------------------------------------------------
    # Create final CSV
    # -----------------------------------------------------

    final_csv = "tweet_final.csv"

    if os.path.exists(final_csv):

        os.remove(final_csv)

    output_columns = [
        'Sl_No',
        'Date',
        'Time_Ny_Now',
        'Tweet_created_at_time_NY',
        'Tweet_created_at_time_IN',
        'ID',
        'Location',
        'Prediction',
        'Tweet'
    ]

    # Keep only columns that exist
    available_columns = [
        column
        for column in output_columns
        if column in pre.columns
    ]

    prediction = pre[
        available_columns
    ].to_csv(
        final_csv,
        index=True
    )

    # -----------------------------------------------------
    # Read final data
    # -----------------------------------------------------

    data = pd.read_csv(
        final_csv
    )

    # -----------------------------------------------------
    # Convert to JSON
    # -----------------------------------------------------

    json_records = data.reset_index().to_json(
        orient='records'
    )

    data = json.loads(
        json_records
    )

    # -----------------------------------------------------
    # Django context
    # -----------------------------------------------------

    context = {
        'd': data
    }

    # -----------------------------------------------------
    # Display table
    # -----------------------------------------------------

    return render(
        request,
        'table.html',
        context
    )
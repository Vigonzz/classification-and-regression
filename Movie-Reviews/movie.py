
"""
Loading IMDB dataset
"""
from tensorflow.keras.datasets import imdb
(train_data, train_labels), (test_data, test_labels) = imdb.load_data(
    num_words=10000)

# Lists of numbers, where each num stands for a word
train_data[0]

# What the model is trying to predict
train_labels[0]

# Checks the highest word number to help confirm 
# the word limit declared earlier (10,000) works
max([max(sequence) for sequence in train_data])

"""
Decoding reviews back to text
"""
# Downloads the dataset dictionary to map a word to a num
word_index = imdb.get_word_index()
# Goes through every (key, value) pair in word_index and
# flips it (value, key)
reverse_word_index = dict(
    [(value, key) for (key, value) in word_index.items()])
# Turns review 0 back into a readable text, where i - 3 will 
# Shift the num back, and if the looked up word does not exist then
# a ? is placed instead of crashing
decoded_review = " ".join(
    [reverse_word_index.get(i - 3, "?") for i in train_data[0]])


"""
Preparing the data. Encoding the integer sequences via multi--hot encoding
"""

import numpy as np

# makes every review the same size by taking in a list of reviews and 
# giving back one grid that has one row per review and column per word
# the gird is the filled with just 0 if word is not used or 1 if it is
def vectorize_sequences(sequences, dimension=10000):
    # Need a fixed size container, builds a blank grid with one row per review
    # and one column per word
    results = np.zeros((len(sequences), dimension))
    # Every review needs its own row, documents each reviews row
    for i, sequence in enumerate(sequences):
        # This loop picks the columns 
        for j in sequence:
            results[i, j] = 1.
    return results
# Converts the training data into a grid of 1s and 0s
x_train = vectorize_sequences(train_data)
# Same conversion but for the test reviews
x_test = vectorize_sequences(test_data)

x_train[0]
# Converts the training labels, into numpy array of decimals
y_train = np.asarray(train_labels).astype("float32")
# Same conversion but do test labels
y_test = np.asarray(test_labels).astype("float32")

""" 
Building the model. It just sets up the layers
"""
# Importing keras provides the model container 
# and layers does the building blocks
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    layers.Dense(16, activation="relu"),
    layers.Dense(16, activation="relu"),
    layers.Dense(1, activation="sigmoid")
])

"""
Compiling the model
"""
model.compile(optimizer="rmsprop",
              loss="binary_crossentropy",
              metrics=["accuracy"])


print(len(train_data))
print(len(test_data))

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

# Create a sequential model
model = keras.Sequential([
    # Dense allows for each of the 10,000 word slots to connect to the 16
    # units (with its own weight)
    # The 16 units are the 16 learned features and relu turns 
    # any negative value into a 0 and keeps the positive values as is
    layers.Dense(16, activation="relu"),
    # Combines the first layer feature into a higher-level pattern
    layers.Dense(16, activation="relu"),
    # Squashes any num into the range 0 to 1 to have to output as a probability
    layers.Dense(1, activation="sigmoid")
])

"""
Compiling the model
"""

# Call compile on the model and use rmsprop to decide how much each 
# weight needs to change after ever batch of reviews
# So the optimizer decides how to adjust the weights to fix the loss
model.compile(optimizer="rmsprop",
              # Gives a wrongness score 
              loss="binary_crossentropy",
              # Reports the percentage of reviews labeled correctly
              metrics=["accuracy"])

"""
Validating your approach:
Setting aside a validation set
"""
# Take the first 10_000 training values as validation data
x_val = x_train[:10000]
# Takes the rest as the training portion
partial_x_train = x_train[10000:]
# Split the labels the same way
y_val = y_train[:10000]
partial_y_train = y_train[10000:]

"""
training the model
"""
# Train tge inputs and labels 
history = model.fit(partial_x_train,
                    partial_y_train,
                    # Runs through the training reviews 20 times 
                    epochs=20,
                    # Batches help conserve memory and speed up the process slightly 
                    batch_size=512,
                    # Scores after batches
                    validation_data=(x_val, y_val))
history_dict = history.history
history_dict.keys()



print(len(train_data))
print(len(test_data))
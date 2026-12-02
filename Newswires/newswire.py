
"""
Loading the Reuters dataset
"""

from tensorflow.keras.datasets import reuters
(train_data, train_labels), (test_data, test_labels) = reuters.load_data(
    num_words=10000)

print(len(train_data))

print(len(test_data))

# Shows one label (0-45) to prove it is now a topic
print(train_data[10])


"""
Decoding newswires back to text
"""

word_index = reuters.get_word_index()
reverse_word_index = dict([(value, key) for (key, value) in word_index.items()])
decoded_newswire = " ".join([reverse_word_index.get(i - 3, "?") for i in
    train_data[0]])


print(train_labels[10])

"""
Preparing the data:
Encoding the input data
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

x_train = vectorize_sequences(train_data)
x_test = vectorize_sequences(test_data)


""" 
Encoding the labels
"""
# Build a zeros' grid of, number of labels, to then loop over the labels
# which then places a 1 in each row at the labels slot
def to_one_hot(labels, dimension=46):
    results = np.zeros((len(labels), dimension))
    for i, label in enumerate(labels):
        results[i, label] = 1.
    return results
# Run the function on the labels and save the results 
y_train = to_one_hot(train_labels)
y_test = to_one_hot(test_labels)



from tensorflow.keras.utils import to_categorical
# Keras built in version of the function, to_one_hot
# Basically a shortcut
y_train = to_categorical(train_labels)
y_test = to_categorical(test_labels)


"""
Building the model:
Model definition
"""
from tensorflow import keras
from tensorflow.keras import layers

model = keras.Sequential([
    # If coming from the IMDBs dataset file, then you will notice that there
    # are twice more units. BUT only because keeping 16 units will be a bottle neck 
    # Since there is a need with this model/topic to separate 46 topics
    layers.Dense(64, activation="relu"),
    # Give one output per topic and is a binary version of crossentropy
    # and examines how the model gave the correct topic
    layers.Dense(46, activation="softmax")
])


# Compiling the model
model.compile(optimizer="rmsprop",
              loss="categorical_crossentropy",
              metrics=["accuracy"])

"""
Validating the approach:
Setting aside a validation
"""

x_val = x_train[:1000]
partial_x_train = x_train[1000:]
y_val = y_train[:1000]
partial_y_train = y_train[1000:]

# Training the model

history = model.fit(partial_x_train,
                    partial_y_train,
                    epochs=20,
                    batch_size=512,
                    validation_data=(x_val, y_val))

# Plotting the training and validation loss

import matplotlib.pyplot as plt
loss = history.history["loss"]
val_loss = history.history["val_loss"]
epochs = range(1, len(loss) + 1)
plt.plot(epochs, loss, "bo", label="Training loss")
plt.plot(epochs, val_loss, "b", label="Validation loss")
plt.title("Training and validation loss")
plt.xlabel("Epochs")
plt.ylabel("Loss")
plt.legend()
plt.show()

# Plotting the training validation accuracy

plt.clf()
acc = history.history["accuracy"]
val_acc = history.history["val_accuracy"]
plt.plot(epochs, acc, "bo", label="Training accuracy")
plt.plot(epochs, val_acc, "b", label="Validation accuracy")
plt.title("Training and validation accuracy")
plt.xlabel("Epochs")
plt.ylabel("Accuracy")
plt.legend()
plt.show()


# Retraining a model from scratch
model = keras.Sequential([
    # three layers 
    # Hidden layer to take the 10,000 word slots and learn 64 features 
    layers.Dense(64, activation="relu"),
    # combines the features into higher-level patterns
    # Recall, that relu lets allows the model to learn a pattern that may differ from
    # a straight line
    # layers.Dense(128, activation="relu"),
    # Output layer 
    # One unit per topic, where softmax helps turn the outputs into
    # 46 probabilities that will add up to 1
    layers.Dense(46, activation="softmax")
])
# Compiles 
model.compile(optimizer="rmsprop",
              loss="categorical_crossentropy",
              metrics=["accuracy"])
# Trains all newswires 
model.fit(x_train,
          y_train,
          epochs=9,
          batch_size=512)
# Tests by running the model on data that has never been seen
results = model.evaluate(x_test, y_test)

print(results)


import copy
# Makes a separate copy of the labels
test_labels_copy = copy.copy(test_labels)
# mixes the copy into random order 
np.random.shuffle(test_labels_copy)
hits_array = np.array(test_labels) == np.array(test_labels_copy)
print(hits_array.mean())

"""
Generating predictions on new data
"""

predictions = model.predict(x_test)

# One probability per topic 
print(predictions[0].shape)

# Adds the 46 numbers together which results to about 1
print(np.sum(predictions[0]))
# The position of the highest probability 
print(np.argmax(predictions[0]))

"""
A different way to handle the labels and the loss:
Keeps the nums as plain numbers, only compile no trains 
"""
y_train = np.array(train_labels)
y_test = np.array(test_labels)


model.compile(optimizer="rmsprop",
              loss="sparse_categorical_crossentropy",
              metrics=["accuracy"])

"""
A model with an information bottleneck:
Diff from IMDB due to the middle layer having only 4 units 
and a 128 batch size
"""

model = keras.Sequential([
    layers.Dense(64, activation="relu"),
    layers.Dense(4, activation="relu"),
    layers.Dense(46, activation="softmax")
])
model.compile(optimizer="rmsprop",
              loss="categorical_crossentropy",
              metrics=["accuracy"])
model.fit(partial_x_train,
          partial_y_train,
          epochs=20,
          batch_size=128,
          validation_data=(x_val, y_val))
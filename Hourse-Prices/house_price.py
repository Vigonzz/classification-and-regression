import numpy as np
import matplotlib.pyplot as plt
from tensorflow import keras
from tensorflow.keras import layers

"""
Loading the Boston housing dataset:
This model focuses on regression 
"""

from tensorflow.keras.datasets import boston_housing
(train_data, train_targets), (test_data, test_targets) = boston_housing.load_data()

# The 404 houses described with the 13 parameters
print(train_data.shape)
# 102 test houses 
print(test_data.shape)
# Provides the prices in thousands of dollars
print(train_targets)

"""
Preparing the data:
Normalizing the data
"""
# Since the features are on different scales, they can range 
# from different numbers making the network treat the higher numbers
# as more important, so normalizing helps keep it ona similar scale
mean = train_data.mean(axis=0)
train_data -= mean
std = train_data.std(axis=0)
train_data /= std
test_data -= mean
test_data /= std

"""
Building the model:
Model definition
"""
# K-fold need a new model for every fold + 1 at the end. So wrapping
# the build and compiling in a function lets us starts with a new one
def build_model():
    model = keras.Sequential([
        # Original was 2 lines but a third one has been added because more capacity helped 
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        layers.Dense(64, activation="relu"),
        # Only has one output which is the predicted price
        layers.Dense(1)
    ])
    # MSE= squared differences
    model.compile(optimizer="rmsprop", loss="mse", metrics=["mae"])
    return model

"""
Validating the approach, using k-fold validation
"""
# K-fold validation
# Splits the data into 4 chunks with a different model for each chunk.
# This is done due to the validation split being too small, and thus, cause variation
# in the scoring
k = 4
# The chunk size
num_val_samples = len(train_data) // k
num_epochs = 100
# Collects the scores per fold
all_scores = []
for i in range(k):
    print(f"Processing fold #{i}")
    val_data = train_data[i * num_val_samples: (i + 1) * num_val_samples]
    val_targets = train_targets[i * num_val_samples: (i + 1) * num_val_samples]
    # Combines everything together everything except the validation chunk
    partial_train_data = np.concatenate(
        [train_data[:i * num_val_samples],
         train_data[(i + 1) * num_val_samples:]],
        axis=0)
    partial_train_targets = np.concatenate(
        [train_targets[:i * num_val_samples],
         train_targets[(i + 1) * num_val_samples:]],
        axis=0)
    # Another new model
    model = build_model()
    model.fit(partial_train_data, partial_train_targets,
              epochs=num_epochs, batch_size=16, verbose=0)
    val_mse, val_mae = model.evaluate(val_data, val_targets, verbose=0)
    # Save the folds MAE
    all_scores.append(val_mae)

print(all_scores)

# Print the average across all 4 folds 
print(np.mean(all_scores))

# Saving the validation logs at each fold

num_epochs = 500
all_mae_histories = []
for i in range(k):
    print(f"Processing fold #{i}")
    val_data = train_data[i * num_val_samples: (i + 1) * num_val_samples]
    val_targets = train_targets[i * num_val_samples: (i + 1) * num_val_samples]
    partial_train_data = np.concatenate(
        [train_data[:i * num_val_samples],
         train_data[(i + 1) * num_val_samples:]],
        axis=0)
    partial_train_targets = np.concatenate(
        [train_targets[:i * num_val_samples],
         train_targets[(i + 1) * num_val_samples:]],
        axis=0)
    # Fit on all of the 404 houses which is 130 epochs
    model = build_model()
    history = model.fit(partial_train_data, partial_train_targets,
                        validation_data=(val_data, val_targets),
                        epochs=num_epochs, batch_size=16, verbose=0)
    mae_history = history.history["val_mae"]
    # Gives 4 lists of 500 nums each
    all_mae_histories.append(mae_history)

# Building the history of successive mean k-fold validation scores
average_mae_history = [
    np.mean([x[i] for x in all_mae_histories]) for i in range(num_epochs)]

# Plotting validation scores
plt.plot(range(1, len(average_mae_history) + 1), average_mae_history)
plt.xlabel("Epochs")
plt.ylabel("Validation MAE")
plt.show()

# Plotting validation scores, excluding the first 10 data points
truncated_mae_history = average_mae_history[10:]
plt.plot(range(1, len(truncated_mae_history) + 1), truncated_mae_history)
plt.xlabel("Epochs")
plt.ylabel("Validation MAE")
plt.show()

# Training the final model
model = build_model()
model.fit(train_data, train_targets,
          epochs=130, batch_size=16, verbose=0)
# Unpacks both results
test_mse_score, test_mae_score = model.evaluate(test_data, test_targets)

print(test_mae_score)

"""
Generating predictions on new data
"""
predictions = model.predict(test_data)
# Gives the models first test houses' predicted price
print(predictions[0])

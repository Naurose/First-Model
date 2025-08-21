import pandas as pd
dataset = pd.read_csv('C:/Users/Naurose Farhan/Desktop/AI_Model/csv/cancer.csv')

x = dataset.drop(columns=['diagnosis(1=m, 0=b)'])
y = dataset['diagnosis(1=m, 0=b)']

# Split the dataset into training and testing sets
from sklearn.model_selection import train_test_split
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size = 0.2)

#Build and train the model
import tensorflow as tf
from tensorflow import keras

model = tf.keras.models.Sequential()

model.add(tf.keras.layers.Dense(256, input_shape = (30,), activation = 'sigmoid'))
model.add(tf.keras.layers.Dense(256, activation = 'sigmoid'))
model.add(tf.keras.layers.Dense(1, activation = 'sigmoid'))

model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
model.fit(x_train, y_train, epochs=100, batch_size=32)

# Evaluate the model
loss, accuracy = model.evaluate(x_test, y_test)
print(f"Test Loss: {loss}")
print(f"Test Accuracy: {accuracy}")

# Make predictions
predictions = model.predict(x_test)
import numpy as np
predictions = np.round(predictions).astype(int)


# Display predictions
for i in range(len(predictions)):
    print(f"Predicted: {predictions[i][0]}, Actual: {y_test.iloc[i]}")
# Save the model
model.save('cancer_model.h5')
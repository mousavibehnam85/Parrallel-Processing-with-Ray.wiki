Welcome to the Parrallel-Processing-with-Ray wiki!
# Parrallel Processing with CPU```````

from tensorflow.keras.layers import Dense, Input, BatchNormalization, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import tensorflow as tf
import ray

# Load the data
house_price_data = pd.read_csv('House_Price_Data.csv')
    # Convert date string to a numeric feature, e.g., days since a reference date
    # Here, assuming 'date' is the column with date strings like '20140527T000000'
house_price_data['date'] = pd.to_datetime(house_price_data['date']).map(pd.Timestamp.toordinal)

# Create the feature matrix X and target variable y
X = house_price_data[['Area', 'Bedrooms', 'Location', 'Condition', 'Ybuilt', 'Grade', 'Floors', 'View', 'Waterfront', 'sqft_living', 'yr_renovated', 'sqft_basement', 'sqft_above', 'sqft_living15', 'sqft_lot15', 'date']]
y = house_price_data['Price']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Shutdown Ray
ray.shutdown()
ray.init(num_cpus=12)
# Initialize Ray

@ray.remote
def train_neural_network(X_train_part, y_train_part):
    # Neural Network architecture

    model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train_part.shape[1],)),
    BatchNormalization(),  # Normalize the input to the next layer
    Dense(256, activation='relu'),
    Dropout(0.2),  # Dropout for regularization
    Dense(1024, activation='relu'),
    Dense(512, activation='relu'),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(64, activation='selu'),
    Dense(32, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)  # Output layer for predicting a single continuous value
    ])
    optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipvalue=0.5)
    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    early_stopping = EarlyStopping(monitor='val_loss', patience=500, restore_best_weights=True)

    # Train the model
    model.fit(X_train_part, y_train_part, epochs=1000, batch_size=256, verbose=1, callbacks=[early_stopping], validation_split=0.1)

    return model

# Split the training data into parts
num_parts = 12  # Adjust this based on the number of CPU cores available
X_train_parts = np.array_split(X_train, num_parts)
y_train_parts = np.array_split(y_train, num_parts)

# Parallel training
models = ray.get([train_neural_network.remote(X_part, y_part) for X_part, y_part in zip(X_train_parts, y_train_parts)])

# Initialize an empty array to store predictions from each sub-model
all_predictions = np.zeros((X_test.shape[0], len(models)))  # Shape: number of test instances x number of models

# Collect predictions from each sub-model
for i, model in enumerate(models):
    # Predict using the current sub-model
    y_pred_submodel = model.predict(X_test)
    
    # Store predictions in the corresponding column of all_predictions. ravel make data 1D
    all_predictions[:, i] = y_pred_submodel.ravel()

# Aggregate predictions by averaging over the second dimension (models)
y_pred_combined = np.mean(all_predictions, axis=1)

# Ensure y_test is a 1D array for comparison
y_test_1d = y_test.ravel()

# Evaluate the aggregated predictions
mse = (np.mean((y_test_1d - y_pred_combined)**2))
print(f"Mean Squared Error(SQRT): {np.sqrt(mse)}")

# Check dimensions
print("Dimension of y_test_1d:", y_test_1d.shape)
print("Dimension of y_pred_combined:", y_pred_combined.shape)

# Save predictions to a file (optional)
predictions = pd.DataFrame({'Actual': y_test_1d, 'Predicted': y_pred_combined})
predictions.to_csv('house_price_predictions_nn.csv', index=False)


<img width="1022" alt="Screenshot 2024-02-07 at 12 05 29 PM" src="https://github.com/mousavibehnam85/Parrallel-Processing-with-Ray/assets/154640858/78e19249-05bf-42d9-bd5f-f58ddaa791d1">


# Parallel Processing with GPU

from tensorflow.keras.layers import Dense, Input
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import pandas as pd
import numpy as np
import tensorflow as tf
import ray

# Ensure TensorFlow is set to use GPUs
gpus = tf.config.experimental.list_physical_devices('GPU')
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu, True)

# Load the data
house_price_data = pd.read_csv('House_Price_Data.csv')
    # Convert date string to a numeric feature, e.g., days since a reference date
    # Here, assuming 'date' is the column with date strings like '20140527T000000'
house_price_data['date'] = pd.to_datetime(house_price_data['date']).map(pd.Timestamp.toordinal)

# Create the feature matrix X and target variable y
X = house_price_data[['Area', 'Bedrooms', 'Location', 'Condition', 'Ybuilt', 'Grade', 'Floors', 'View', 'Waterfront', 'sqft_living', 'yr_renovated', 'sqft_basement', 'sqft_above', 'sqft_living15', 'sqft_lot15', 'date']]
y = house_price_data['Price']

# Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split the data into training and testing sets
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Shutdown Ray
ray.shutdown()

# Initialize Ray, specifying the number of GPUs to use
ray.init(num_gpus=40)

@ray.remote(num_gpus=1)  # Specify that each task should use one GPU
def train_neural_network(X_train_part, y_train_part):
    # Set TensorFlow to use a specific GPU, preventing TensorFlow from consuming all GPU memory
    gpus = tf.config.experimental.list_physical_devices('GPU')
    if gpus:
        try:
            # Restrict TensorFlow to only use the GPU allocated by Ray
            tf.config.experimental.set_visible_devices(gpus[ray.get_gpu_ids()[0]], 'GPU')
            # Enable memory growth for the allocated GPU to prevent TensorFlow from consuming all GPU memory
            tf.config.experimental.set_memory_growth(gpus[ray.get_gpu_ids()[0]], True)
        except RuntimeError as e:
            # Handle potential errors
            print(e)

    # Neural Network architecture
    model = Sequential([
    Dense(256, activation='relu', input_shape=(X_train_part.shape[1],)),
    BatchNormalization(),  # Normalize the input to the next layer
    Dense(256, activation='relu'),
    Dropout(0.2),  # Dropout for regularization
    Dense(1024, activation='relu'),
    Dense(512, activation='relu'),
    Dense(128, activation='relu'),
    Dense(64, activation='relu'),
    Dense(64, activation='selu'),
    Dense(32, activation='relu'),
    Dense(32, activation='relu'),
    Dense(1)  # Output layer for predicting a single continuous value
    ])

    # Compile the model
    model.compile(optimizer='adam', loss='mean_squared_error')

    early_stopping = EarlyStopping(monitor='val_loss', patience=500, restore_best_weights=True)

    # Train the model
    model.fit(X_train_part, y_train_part, epochs=1000, batch_size=256, verbose=1, callbacks=[early_stopping], validation_split=0.1)

    return model

# Split the training data into parts equal to the number of GPUs
X_train_parts = np.array_split(X_train, 40)
y_train_parts = np.array_split(y_train, 40)

# Parallel training across GPUs
models = ray.get([train_neural_network.remote(X_part, y_part) for X_part, y_part in zip(X_train_parts, y_train_parts)])

# Initialize an empty array to store predictions from each sub-model
all_predictions = np.zeros((X_test.shape[0], len(models)))

# Collect predictions from each sub-model
for i, model in enumerate(models):
    # Predict using the current sub-model
    y_pred_submodel = model.predict(X_test)
    
    # Store predictions in the corresponding column of all_predictions
    all_predictions[:, i] = y_pred_submodel.ravel()

# Aggregate predictions by averaging over the second dimension (models)
y_pred_combined = np.mean(all_predictions, axis=1)

# Ensure y_test is a 1D array for comparison
y_test_1d = y_test.ravel()

# Evaluate the aggregated predictions
mse = (np.mean((y_test_1d - y_pred_combined)**2))
print(f"Mean Squared Error(SQRT): {np.sqrt(mse)}")

# Check dimensions
print("Dimension of y_test_1d:", y_test_1d.shape)
print("Dimension of y_pred_combined:", y_pred_combined.shape)

<img width="1007" alt="Screenshot 2024-02-07 at 12 07 19 PM" src="https://github.com/mousavibehnam85/Parrallel-Processing-with-Ray/assets/154640858/ce2c0bc8-de7a-4e3f-9733-80ccdcb223d9">



import pandas as pd
import numpy as np
import tensorflow as tf
from tensorflow.keras.layers import Dense, BatchNormalization, Dropout
from tensorflow.keras.callbacks import EarlyStopping
from tensorflow.keras.models import Sequential
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import ray

def configure_tensorflow_gpus():
    gpus = tf.config.experimental.list_physical_devices('GPU')
    for gpu in gpus:
        tf.config.experimental.set_memory_growth(gpu, True)

@ray.remote
def preprocess_data(chunk, mean, scale):
    return (chunk - mean) / scale

@ray.remote(num_gpus=1)
def train_neural_network(X_train_part, y_train_part):
    configure_tensorflow_gpus()
    
    model = Sequential([
        Dense(256, activation='relu', input_shape=(X_train_part.shape[1],)),
        BatchNormalization(),
        Dense(256, activation='relu'),
        Dropout(0.2),
        Dense(1024, activation='relu'),
        Dense(512, activation='relu'),
        Dense(128, activation='relu'),
        Dense(64, activation='relu'),
        Dense(64, activation='selu'),
        Dense(32, activation='relu'),
        Dense(32, activation='relu'),
        Dense(1)
    ])
    
    model.compile(optimizer='adam', loss='mean_squared_error')
    
    early_stopping = EarlyStopping(monitor='val_loss', patience=10, restore_best_weights=True)
    
    model.fit(X_train_part, y_train_part, epochs=100, batch_size=128, verbose=1, callbacks=[early_stopping], validation_split=0.1)
    
    return model

def main():
    ray.shutdown()
    ray.init(num_cpus=12, num_gpus=4)

    house_price_data = pd.read_csv('House_Price_Data.csv')
    
    # Convert date string to a numeric feature, e.g., days since a reference date
    # Here, assuming 'date' is the column with date strings like '20140527T000000'
    house_price_data['date'] = pd.to_datetime(house_price_data['date']).map(pd.Timestamp.toordinal)
    
    X = house_price_data.drop(columns=['Price'])
    y = house_price_data['Price']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    scaler = StandardScaler().fit(X_train)
    mean, scale = scaler.mean_, scaler.scale_
    
    data_chunks = np.array_split(X_train, 12)
    processed_chunks = ray.get([preprocess_data.remote(chunk, mean, scale) for chunk in data_chunks])
    X_train_processed = np.concatenate(processed_chunks)
    
    X_test_processed = (X_test - mean) / scale

    X_train_parts = np.array_split(X_train_processed, 4)
    y_train_parts = np.array_split(y_train, 4)

    models = ray.get([train_neural_network.remote(X_part, y_part) for X_part, y_part in zip(X_train_parts, y_train_parts)])

    all_predictions = np.array([model.predict(X_test_processed) for model in models]).squeeze().T
    y_pred_combined = np.mean(all_predictions, axis=1)
    
    rmse = np.sqrt(np.mean((y_test - y_pred_combined) ** 2))
    print(f"Root Mean Squared Error: {rmse}")

    comparison_df = pd.DataFrame({'Actual': y_test, 'Predicted': y_pred_combined})
    comparison_df.to_csv('model_predictions_comparison.csv', index=False)
    print("Saved the predictions comparison to 'model_predictions_comparison.csv'.")

if __name__ == "__main__":
    main()


<img width="1002" alt="Screenshot 2024-02-07 at 12 08 41 PM" src="https://github.com/mousavibehnam85/Parrallel-Processing-with-Ray/assets/154640858/0e9e0f20-e69a-4d78-8f7a-38633e011b54">

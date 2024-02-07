```````Welcome to the Parrallel-Processing-with-Ray wiki!```````
```````# Parrallel Processing with CPU```````

```````from tensorflow.keras.layers import Dense, Input, BatchNormalization, Dropout```````
```````from tensorflow.keras.callbacks import EarlyStopping```````
```````from tensorflow.keras.models import Sequential```````
```````from sklearn.model_selection import train_test_split```````
```````from sklearn.preprocessing import StandardScaler```````
```````import pandas as pd```````
```````import numpy as np```````
```````import tensorflow as tf```````
```````import ray```````

```````# Load the data```````
```````house_price_data = pd.read_csv('House_Price_Data.csv')```````
    ```````# Convert date string to a numeric feature, e.g., days since a reference date```````
    ```````# Here, assuming 'date' is the column with date strings like '20140527T000000'```````
```````house_price_data['date'] = pd.to_datetime(house_price_data['date']).map(pd.Timestamp.toordinal)```````

```````# Create the feature matrix X and target variable y```````
```````X = house_price_data[['Area', 'Bedrooms', 'Location', 'Condition', 'Ybuilt', 'Grade', 'Floors', 'View', 'Waterfront', 'sqft_living', 'yr_renovated', 'sqft_basement', 'sqft_above', 'sqft_living15', 'sqft_lot15', 'date']]```````
```````y = house_price_data['Price']```````

```````# Standardize features```````
```````scaler = StandardScaler()```````
```````X_scaled = scaler.fit_transform(X)```````

```````# Split the data into training and testing sets```````
```````X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)```````

```````# Shutdown Ray```````
```````ray.shutdown()```````
```````ray.init(num_cpus=12)```````
```````# Initialize Ray```````

```````@ray.remote```````
```````def train_neural_network(X_train_part, y_train_part):```````
    ```````# Neural Network architecture```````

    ```````model = Sequential([```````
    ```````Dense(256, activation='relu', input_shape=(X_train_part.shape[1],)),```````
    ```````BatchNormalization(),  # Normalize the input to the next layer```````
    ```````Dense(256, activation='relu'),```````
    ```````Dropout(0.2),  # Dropout for regularization```````
    ```````Dense(1024, activation='relu'),```````
    ```````Dense(512, activation='relu'),```````
    ```````Dense(128, activation='relu'),```````
    ```````Dense(64, activation='relu'),```````
    ```````Dense(64, activation='selu'),```````
    ```````Dense(32, activation='relu'),```````
    ```````Dense(32, activation='relu'),```````
    ```````Dense(1)  # Output layer for predicting a single continuous value```````
    ```````])```````
    ```````optimizer = tf.keras.optimizers.Adam(learning_rate=0.001, clipvalue=0.5)```````
    ```````# Compile the model```````
    ```````model.compile(optimizer='adam', loss='mean_squared_error')```````

    ```````early_stopping = EarlyStopping(monitor='val_loss', patience=500, restore_best_weights=True)```````

    ```````# Train the model```````
    ```````model.fit(X_train_part, y_train_part, epochs=1000, batch_size=256, verbose=1, callbacks=[early_stopping], validation_split=0.1)```````

    ```````return model```````

```````# Split the training data into parts```````
```````num_parts = 12  # Adjust this based on the number of CPU cores available```````
```````X_train_parts = np.array_split(X_train, num_parts)```````
```````y_train_parts = np.array_split(y_train, num_parts)```````

```````# Parallel training```````
```````models = ray.get([train_neural_network.remote(X_part, y_part) for X_part, y_part in zip(X_train_parts, y_train_parts)])```````

```````# Initialize an empty array to store predictions from each sub-model```````
```````all_predictions = np.zeros((X_test.shape[0], len(models)))  # Shape: number of test instances x number of models```````

```````# Collect predictions from each sub-model```````
```````for i, model in enumerate(models):```````
    ```````# Predict using the current sub-model```````
    ```````y_pred_submodel = model.predict(X_test)```````
    
    ```````# Store predictions in the corresponding column of all_predictions. ravel make data 1D```````
    ```````all_predictions[:, i] = y_pred_submodel.ravel()```````

```````# Aggregate predictions by averaging over the second dimension (models)```````
```````y_pred_combined = np.mean(all_predictions, axis=1)```````

```````# Ensure y_test is a 1D array for comparison```````
```````y_test_1d = y_test.ravel()```````

```````# Evaluate the aggregated predictions```````
```````mse = (np.mean((y_test_1d - y_pred_combined)**2))```````
```````print(f"Mean Squared Error(SQRT): {np.sqrt(mse)}")```````

```````# Check dimensions```````
```````print("Dimension of y_test_1d:", y_test_1d.shape)```````
```````print("Dimension of y_pred_combined:", y_pred_combined.shape)```````

```````# Save predictions to a file (optional)```````
```````predictions = pd.DataFrame({'Actual': y_test_1d, 'Predicted': y_pred_combined})```````
```````predictions.to_csv('house_price_predictions_nn.csv', index=False)```````



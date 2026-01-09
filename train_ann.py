import pandas as pd, numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense
from tensorflow.keras.utils import to_categorical

data = pd.read_csv("psl_dataset.csv",header=None)
X = data.iloc[:,:-1].values
y = data.iloc[:,-1].values
encoder = LabelEncoder()
y = to_categorical(encoder.fit_transform(y))
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2)
model = Sequential([
    Dense(128,activation='relu',input_shape=(X.shape[1],)),
    Dense(64,activation='relu'),
    Dense(y.shape[1],activation='softmax')
])
model.compile(optimizer='adam',loss='categorical_crossentropy',metrics=['accuracy'])
model.fit(X_train,y_train,epochs=50,batch_size=32)
model.save("model/ann_model.h5")
print("Accuracy:",model.evaluate(X_test,y_test)[1])

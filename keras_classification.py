from keras.datasets import mnist
from keras.models import Sequential
from keras.layers import Dense
from keras.layers import Input
from keras.utils import to_categorical

import matplotlib.pyplot as plt

# read the data

(X_train , y_train) , (X_test , y_test) = mnist.load_data()

#print(X_train.shape)

plt.imshow(X_train[0])

# flatten the image in one dimensional

num_pixels = X_train.shape[1] * X_train.shape[2]  

X_train = X_train.reshape(X_train.shape[0] , num_pixels).astype('float32')
X_test = X_test.reshape(X_test.shape[0] , num_pixels).astype('float32')

# normalize the inputs
X_train = X_train/255
X_test = X_test/255

# one hot encode outputs

y_train = to_categorical(y_train)
y_test = to_categorical(y_test)

num_classes = y_test.shape[1]

#print(y_train.shape)

# Build a neural Network

def classification_model():
    # Create a model 
    model = Sequential()
    model.add(Input(shape=(num_pixels,)))
    model.add(Dense(num_pixels , activation='relu'))
    model.add(Dense(100 , activation='relu'))
    model.add(Dense(num_classes , activation='softmax'))

    # Compile the model

    model.compile(optimizer='adam' , loss='categorical_crossentropy' , metrics=['accuracy'])

    return model

# Train and test the model

model = classification_model()

model.fit(X_train,y_train,validation_data=(X_test,y_test),epochs=10,verbose=2)

# evaluate the modek

score = model.evaluate(X_test,y_test,verbose=0)








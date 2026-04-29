import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import tensorflow as tf
from keras.api.preprocessing.image import load_img
from keras.src.models import Sequential, Model
from keras.src.layers import Dense, Conv2D, Dropout, Flatten, MaxPooling2D, Input
import warnings
from tqdm import tqdm
from keras.api.callbacks import EarlyStopping 
warnings.filterwarnings('ignore')

base_dir = 'D:/Project/UTKFace/'

img_paths = []
age_label = []
gender_label = []

for filename in tqdm(os.listdir(base_dir)):
    img_path = os.path.join(base_dir,filename)
    temp = filename.split('_')
    age = int(temp[0])
    gender = int(temp[1])
    img_paths.append(img_path)
    age_label.append(age)
    gender_label.append(gender)

df = pd.DataFrame()

df['image'], df['age'], df['gender'] = img_paths,age_label,gender_label

gender_dict = {0:'Male', 1:'Female'}

from PIL import Image
def extract_featurs(images):
    features = []
    for image in tqdm(images):
        img = Image.open(image).convert('L')
        img = img.resize((128,128), Image.Resampling.LANCZOS)
        img = np.array(img,dtype=np.float32)/255.0
        features.append(img)
    
    features = np.array(features)
    features = features.reshape(len(features),128,128,1)
    return features

X = extract_featurs(df['image'])

npa_gender = np.array(df['gender'])
npa_age = np.array(df['age'])

input_shape = (128,128,1)

inputs = Input(shape = input_shape)

conv_1 = Conv2D(32,kernel_size=(3,3),activation='relu') (inputs)
maxp_1 = MaxPooling2D(pool_size=(2, 2)) (conv_1)

conv_2 = Conv2D(64,kernel_size=(3,3),activation='relu') (maxp_1)
maxp_2 = MaxPooling2D(pool_size=(2, 2)) (conv_2)

conv_3 = Conv2D(128,kernel_size=(3,3),activation='relu') (maxp_2)
maxp_3 = MaxPooling2D(pool_size=(2, 2)) (conv_3)

conv_4 = Conv2D(256,kernel_size=(3,3),activation='relu') (maxp_3)
maxp_4 = MaxPooling2D(pool_size=(2, 2)) (conv_4)

flatten = Flatten()(maxp_4)

dense_1 = Dense(256, activation='relu') (flatten)
dense_2 = Dense(256, activation='relu') (flatten)

dropout_1 = Dropout(0.3) (dense_1)
dropout_2 = Dropout(0.3) (dense_2)

output_1 = Dense(1,activation='sigmoid', name = 'gender_out') (dropout_1)    #for gender
output_2 = Dense(1,activation='linear', name = 'age_out') (dropout_2)       #for age

model = Model(inputs=[inputs], outputs = [output_1,output_2])

X_train, X_val, gender_train, gender_val, age_train, age_val = train_test_split(
    X, npa_gender, npa_age, test_size=0.2, random_state=42, shuffle=True)

model.compile(
    loss=['binary_crossentropy', 'mae'], 
    optimizer='adam', 
    metrics={'gender_out': 'accuracy', 'age_out': 'mae'}
    )

early_stopping = EarlyStopping(
    monitor='val_loss',      
    patience=5,
    restore_best_weights=True
)

history = model.fit(
    x=X_train,  
    y=[gender_train, age_train],  
    batch_size=32,
    epochs=30,
    validation_data=(X_val, [gender_val, age_val]),  
    callbacks=[early_stopping]
    )

plt.figure(figsize=(8, 5))
plt.plot(history.history['gender_out_accuracy'], label='Train Accuracy')
plt.plot(history.history['val_gender_out_accuracy'], label='Validation Accuracy')
plt.title('Gender Prediction Accuracy')
plt.xlabel('Epoch')
plt.ylabel('Accuracy')
plt.legend()
plt.grid(True)
plt.savefig('gender_accuracy2.png')  
plt.close()

plt.figure(figsize=(8, 5))
plt.plot(history.history['age_out_mae'], label='Train MAE')
plt.plot(history.history['val_age_out_mae'], label='Validation MAE')
plt.title('Age Prediction MAE')
plt.xlabel('Epoch')
plt.ylabel('Mean Absolute Error')
plt.legend()
plt.grid(True)
plt.savefig('age_mae2.png')  
plt.close()

model.save('age_gender_model3.keras')  


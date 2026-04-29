import cv2
import numpy as np
from collections import deque, Counter
from keras.api.models import load_model

age_ranges = [(1, 5),(6, 10),(11, 15),(16, 20),(21, 25),(26, 30),
              (31, 35),(36, 40),(41, 45),(46, 50),(51, 55),(56, 60),
              (61, 65),(66, 70),(71, 75),(76, 80),(81, 85),(86, 90),
              (91, 95),(96, 100)]

def get_age_range(age):
    for start, end in age_ranges:
        if start <= age <= end:
            return f"{start}-{end}"
    return "100+"

model = load_model('age_gender_model3.keras', compile=False)
harcascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
cam = cv2.VideoCapture(0)


gender_buffer = deque(maxlen=9)
age_buffer = deque(maxlen=9)

while True:
    ret, frame = cam.read()
    if not ret:
        break

    gray_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = harcascade.detectMultiScale(gray_frame, scaleFactor=1.1, minNeighbors=5)

    for (x, y, w, h) in faces:
        face = gray_frame[y:y+h, x:x+w]
        face = cv2.resize(face, (128, 128))
        face = face.astype('float32') / 255.0
        face = np.expand_dims(face, axis=-1)
        face = np.expand_dims(face, axis=0)

        gender_pred, age_pred = model.predict(face, verbose=0)

        gender_buffer.append("Female" if gender_pred[0][0] > 0.5 else "Male")
        age_buffer.append(int(age_pred[0][0]))
    

        gender_mode = Counter(gender_buffer).most_common(1)[0][0]
        age_avg = int(sum(age_buffer) / len(age_buffer))
        age_range = get_age_range(age_avg)

        label = f"{gender_mode}, Age: {age_range}"
        cv2.rectangle(frame, (x, y), (x + w, y + h), (255, 0, 0), 2)
        cv2.putText(frame, label, (x, y - 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

    cv2.imshow('Age & Gender Prediction', frame)

    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cam.release()
cv2.destroyAllWindows()

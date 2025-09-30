'''
Anggotta:
Muhammad Apta CHandrakanta - 2702317765
Jonathan Samuel Giroth - 2702317790
Fajri Arsya Putra - 2702323931
'''
import cv2         
import threading   
import playsound   

fire_cascade = cv2.CascadeClassifier('fire_detection_cascade_model.xml')

# To start the camera, use "0" for laptop inbuilt camera
# and "1" for USB attached camera
vid = cv2.VideoCapture(0)

def play_alarm_sound_function(): 
    playsound.playsound('fire_alarm.mp3', True)
    print("Fire alarm ended")

def play_evacuation_message_function():
    for _ in range(2):  
        playsound.playsound('EF EVAC Message 001.mp3', True)
    print("Evacuation message ended")

sounds_played = False
fire_text_displayed = False

while True:
    ret, frame = vid.read()
    if not ret:
        break

    fire = fire_cascade.detectMultiScale(frame, 1.2, 5)

    if len(fire) > 0:
        print("Fire detected!")

        for (x, y, w, h) in fire:
            cv2.rectangle(frame, (x - 20, y - 20), (x + w + 20, y + h + 20), (255, 0, 0), 2)

        if not sounds_played:
            threading.Thread(target=play_alarm_sound_function).start()
            threading.Thread(target=play_evacuation_message_function).start()
            sounds_played = True

        fire_text_displayed = True

    if fire_text_displayed:
        font = cv2.FONT_HERSHEY_SIMPLEX
        text = "FIRE"
        text_size = cv2.getTextSize(text, font, 3, 10)[0]
        text_x = (frame.shape[1] - text_size[0]) // 2
        text_y = (frame.shape[0] + text_size[1]) // 2

        overlay = frame.copy()
        alpha = 0.2
        rect_start = (0, text_y - text_size[1] - 10)
        rect_end = (frame.shape[1], text_y + 10)
        cv2.rectangle(overlay, rect_start, rect_end, (0, 0, 255), -1)
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        cv2.putText(frame, text, (text_x, text_y), font, 3, (255, 255, 255), 10, cv2.LINE_AA)

    cv2.imshow('frame', frame)
    
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

vid.release()
cv2.destroyAllWindows()

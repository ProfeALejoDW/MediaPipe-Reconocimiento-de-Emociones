import cv2

# cargar los archivos XML 

face_cascada= cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
smile_cascada= cv2.CascadeClassifier("haarcascade_smile.xml")
eye_cascada = cv2.CascadeClassifier("haarcascade_eye.xml")

# iniciar la camara 

camara = cv2.VideoCapture(0)
camara.set( cv2.CAP_PROP_FRAME_WIDTH,1280)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT,720)

cv2.namedWindow('me', cv2.WINDOW_NORMAL)
cv2.resizeWindow('me', 1280,720)

while True:
    ret, frame = camara.read()
    if not ret:
        break
    
    frame = cv2.flip(frame,1)
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    
    # detectar el rostro 
    faces = face_cascada.detectMultiScale(gray,1.3 , 5)
    
    # barrido de captura 
    for ( x,y,w,h) in faces:
        rostro_gray= gray[y:y+h , x:x+w]
        rostro_color = frame [y:y+h ,x:x+w]

        # cargar cerebro de ojos 
        ojos = eye_cascada.detectMultiScale(rostro_gray, scaleFactor=1.1, minNeighbors= 10)
    
        #cargar cerebro de sonrisa
        sonrisas = smile_cascada.detectMultiScale(rostro_gray , scaleFactor=1.3, minNeighbors=20)
    
        # LOGICA EMOCIONAL 
    
        if len(sonrisas)>0 and len(ojos)>=1: 
            emocion = " Feliz "
            color=(255,0,0)
        elif len(sonrisas) ==0  and len (ojos)>=2:
            emocion = " Normal "    
            color = (0,255,0)
        elif len(sonrisas)>0  and len(ojos)>=2:
            emocion = " Sorprendido"
            color =(0,0,255)
        elif len(sonrisas)== 0  and len(ojos)<=1: 
            emocion = " Enojado"
            color= (20,40,200)
    
        else: 
            emocion = " Desconocida "
            color= (100,100,100)
        
        
        cv2.rectangle(frame,(x,y), ( x+w,y+h),color, 2)
        cv2.putText(frame, emocion,(x,y-20), cv2.FONT_HERSHEY_SIMPLEX,1.2 , color,3)
    
        cv2.imshow(" Mas emociones", frame)
    
    if cv2.waitKey(1) & 0XFF == ord('z'):
        break

camara.release()
cv2.destroyAllWindows()
    
    
    
    
        
        
        
        
        
        
        
        
        
        
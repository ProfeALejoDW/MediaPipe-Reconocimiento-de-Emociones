import cv2

# cargar los archivos xml
face_cascada = cv2.CascadeClassifier("haarcascade_frontalface_default.xml")
smile_cascada = cv2.CascadeClassifier("haarcascade_smile.xml")

# activar a la camara 
camara = cv2.VideoCapture(0)
camara.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
camara.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

cv2.namedWindow('em', cv2.WINDOW_NORMAL)
cv2.resizeWindow('em',1280,720)

while True: 
    ret, frame = camara.read()
    if not ret:
        break
    
    frame = cv2.flip ( frame, 1)
    gris = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # detecta la cara 
    caras = face_cascada.detectMultiScale(gris,1.3 ,5)

    for ( x,y,w,h) in caras:
        roi_gray = gris [y:y+h ,x:x+w]  # llama a la escala de la imagen detectada en gris 
        roi_color = frame [y:y+h , x:x+w]  # captura lo que ve la camara 
        
        # saber si sonrie ?
        
        sonrisas = smile_cascada.detectMultiScale(roi_gray, scaleFactor=1.8 , minNeighbors=20)
        
        # mostrar resultados de control 
        
        if  len(sonrisas)>0:
            estado = "Estas Feliz"
            color = (0,255,0)
        else:
            estado = "xq tan Serio ?"
            color = (0,0,255)
            
        # dibujar un rectangulo para que muestre lo que detecte
        
        cv2.rectangle(frame, (x,y), (x+w , y+h),color,2)
        cv2.putText(frame,estado, (x,y-50),cv2.FONT_HERSHEY_SIMPLEX,1.2,color,3)
        
    cv2.imshow("Detector de sonrisas", frame)
    
    if cv2.waitKey(1) & 0xFF == ord('i'):
        break

camara.release()
cv2.destroyAllWindows()
        
        
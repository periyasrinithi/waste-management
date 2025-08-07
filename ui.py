import streamlit as st
from tensorflow.keras.models import load_model
import cv2
import numpy as np
import tempfile
from streamlit_webrtc import webrtc_streamer,VideoProcessorBase, WebRtcMode

ml=load_model(".h5")

class_name=["Non-Recyclable","Organic","Recyclable"]

st.set_page_config(page_title="Waste management",layout="wide")

st.title("♻ Waste Management 🗑")

def draw_predict(frame):
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    blur=cv2.GaussianBlur(gray,(5,5),0)
    _,thresh=cv2.threashold(blur,60,225,cv2.THRESH_BINARY)
    conour,_=cv2.findContours(thresh,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
    for c in conour:
        area=cv2.contourArea(c)
        if area>1000:
            x,y,w,h=cv2.boundingRect(c)
            cv2.rectangle(frame,(x,y),(x+w,y+h),(255,0,0),3)
    imgg=cv2.resize(frame,224,224)
    imgg=imgg/25.0
    exp_dim=np.expand_dims(imgg,axis=0)
    prd=ml.predict(exp_dim)
    response=np.argmax(prd)
    label=class_name[response]
    cv2.putText(frame,f"{label}-{response}",(15,25),cv2.FONT_HERSHEY_SIMPLEX,2,(0,225,0),2)
    return frame,label


tab1,tab2,tab3=st.tabs(["📁Upload Video","📸Webcam","🤖 chatgpt"])

with tab1:
    st.header("Upload the video📽")
    upl=st.file_uploader("Upload the Video ",type=["mp4","mkv","avi","mov"])
    if upl:
        vid_fil=tempfile.NameTemporaryFile(delete=False)
        vid_fil.write(upl.read())
        cap=cv2.VideoCapture(vid_fil.name)
        sf=st.empty()
        while cap.isOpened():
            ret,frame=cap.read()
            if not ret:
                break
            frame,label=draw_predict(frame)
            frame=cv2.resize(frame,(640,320))
            sf.image(frame,channels="BGR")
        cap.release()
import cv2
import numpy as np
import torch
import torch.nn as nn
from cvzone.HandTrackingModule import HandDetector

# Constants
IMG_HEIGHT = 64
IMG_WIDTH = 64
DEVICE = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
OFFSET = 20
IMG_SIZE = 300

class ASLNet(nn.Module):
    def __init__(self, num_classes):
        super(ASLNet, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2)
        )
        
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(64 * 8 * 8, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

def load_model_and_classes():
    # Load class names
    class_names = np.load('class_names.npy', allow_pickle=True)
    
    # Create and load model
    model = ASLNet(len(class_names)).to(DEVICE)
    model.load_state_dict(torch.load('asl_model.pth'))
    model.eval()
    
    return model, class_names

def preprocess_frame(frame):
    # Convert to RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    # Resize
    frame_resized = cv2.resize(frame_rgb, (IMG_HEIGHT, IMG_WIDTH))
    # Change to (C, H, W) format
    frame_transposed = frame_resized.transpose(2, 0, 1)
    # Normalize
    frame_normalized = frame_transposed / 255.0
    # Add batch dimension and convert to tensor
    frame_tensor = torch.FloatTensor(frame_normalized).unsqueeze(0).to(DEVICE)
    return frame_tensor

def main():
    print("Loading model...")
    model, class_names = load_model_and_classes()
    print(f"Model loaded successfully. Found {len(class_names)} classes.")
    
    # Initialize webcam and hand detector
    print("Initializing webcam and hand detector...")
    cap = cv2.VideoCapture(0)
    detector = HandDetector(maxHands=1)
    
    if not cap.isOpened():
        print("Error: Could not open webcam")
        return
    
    print("Press 'q' to quit")
    
    while True:
        ret, frame = cap.read()
        if not ret:
            print("Error: Could not read frame")
            break
            
        # Create a copy of the frame for drawing
        display_frame = frame.copy()
        
        # Detect hands
        hands, frame = detector.findHands(frame)
        
        if hands:
            hand = hands[0]
            x, y, w, h = hand['bbox']
            
            # Ensure the crop coordinates are within bounds
            x1, y1 = max(0, x - OFFSET), max(0, y - OFFSET)
            x2, y2 = min(frame.shape[1], x + w + OFFSET), min(frame.shape[0], y + h + OFFSET)
            
            # Extract hand region
            hand_crop = frame[y1:y2, x1:x2]
            
            if hand_crop.size > 0:
                # Create white background
                img_white = np.full((IMG_SIZE, IMG_SIZE, 3), 255, dtype=np.uint8)
                
                # Calculate aspect ratio
                aspect_ratio = h / w
                
                try:
                    if aspect_ratio > 1:
                        # Height is greater than width
                        k = IMG_SIZE / h
                        w_cal = int(k * w)
                        img_resize = cv2.resize(hand_crop, (w_cal, IMG_SIZE))
                        w_gap = int((IMG_SIZE - w_cal) / 2)
                        img_white[:, w_gap:w_cal + w_gap] = img_resize
                    else:
                        # Width is greater than height
                        k = IMG_SIZE / w
                        h_cal = int(k * h)
                        img_resize = cv2.resize(hand_crop, (IMG_SIZE, h_cal))
                        h_gap = int((IMG_SIZE - h_cal) / 2)
                        img_white[h_gap:h_cal + h_gap, :] = img_resize
                    
                    # Preprocess the white background image for prediction
                    processed_img = preprocess_frame(img_white)
                    
                    # Make prediction
                    with torch.no_grad():
                        outputs = model(processed_img)
                        probabilities = torch.nn.functional.softmax(outputs, dim=1)
                        confidence, predicted = torch.max(probabilities, 1)
                        
                        predicted_class = class_names[predicted.item()]
                        confidence = confidence.item()
                    
                    # Draw prediction box and text
                    cv2.rectangle(display_frame, (x - OFFSET, y - OFFSET - 50),
                                (x - OFFSET + 90, y - OFFSET - 50 + 50), (255, 0, 255), cv2.FILLED)
                    cv2.putText(display_frame, f"{predicted_class}: {confidence:.2f}", 
                              (x, y - 26), cv2.FONT_HERSHEY_COMPLEX, 1.7, (255, 255, 255), 2)
                    cv2.rectangle(display_frame, (x - OFFSET, y - OFFSET),
                                (x + w + OFFSET, y + h + OFFSET), (255, 0, 255), 4)
                    
                    # Show the processed images
                    cv2.imshow("Hand Crop", hand_crop)
                    cv2.imshow("White Background", img_white)
                    
                except Exception as e:
                    print(f"Error processing frame: {e}")
                    continue
        
        # Show main frame
        cv2.imshow('ASL Detection', display_frame)
        
        # Break loop on 'q' press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main() 
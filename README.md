# Car Color Detection & Person Counter
🚗 Car Color Detection Machine learning model
A computer vision project that combines YOLOv8 object detection and MobileNetV2 transfer learning to detect vehicles and people, classify detected vehicle colors, count objects, and visualize the results through an interactive Gradio interface.

The project demonstrates an end-to-end computer vision pipeline covering dataset preparation, model training, inference, visualization, and a simple web-based interface.

✨ Features

	•	🚗 Detect vehicles in traffic-scene images
	•	👤 Detect and count people
	•	🎨 Classify the color of detected vehicles
	•	🔴 Draw a red bounding box around blue vehicles
	•	🔵 Draw a blue bounding box around other detected vehicles
	•	🟢 Draw a green bounding box around people
	•	📊 Display vehicle and people counts
	•	📈 Generate a color-wise vehicle breakdown
	•	🖼️ Save annotated output images
	•	🌐 Interactive Gradio web interface
	•	🧠 Uses transfer learning with MobileNetV2 for color classification
	•	⚡ Supports CPU and CUDA-enabled PyTorch environments

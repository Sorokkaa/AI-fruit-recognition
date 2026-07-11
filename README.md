# Fruit Recognition AI Agent

A desktop application leveraging a custom multi-task Deep Learning model to simultaneously classify fruit types and their colors. The project demonstrates the integration of TensorFlow neural networks with a modern graphical user interface and real-time data visualization.

## Tech Stack
**Machine Learning:** Python, TensorFlow, Keras, NumPy  
**Desktop UI:** Tkinter, ttkbootstrap, Pillow (PIL)  
**Data Analytics:** Matplotlib  

## Core Functionality
*   **Multi-Task Neural Network:** Predicts both the category of the fruit and its dominant color using a dual-head Keras model.
*   **Modern GUI:** Features an interactive dashboard built with ttkbootstrap for a sleek, responsive design and comfortable user experience.
*   **Data Visualization:** Automatically groups processed images and generates real-time analytical charts using Matplotlib to display recognition statistics.
*   **Batch Processing & Filtering:** Supports batch uploading of test datasets and implements custom logic to filter specific anomalies during the prediction phase.

## Setup Instructions
To run this application locally, ensure you have Python installed, then install the required dependencies:
`pip install tensorflow numpy matplotlib pillow ttkbootstrap`

*Note: The trained model file (`fruits_multitask_model.keras`) and label maps (`label_maps.pkl`) must be placed in the root directory before launching the application.*
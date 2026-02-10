# Plant Growth Predictor

A comprehensive web application for predicting plant diseases and monitoring plant growth. This application uses deep learning models to identify plant diseases from leaf images and provide recommendations for treatment and care.

## Features

- **Plant Disease Classification**: Identify diseases on multiple plant types (Apple, Capsicum, Cherry, Corn, Grape, Peach, Potato, Rice, Strawberry, Tomato)
- **Plant Detection**: Detect plants using YOLO object detection
- **Plant Identification**: Identify plant species from images
- **Growth Monitoring**: Track and predict plant growth over time
- **Personalized Recommendations**: Get treatment recommendations based on detected diseases
- **User Authentication**: Secure login and signup functionality
- **Interactive Dashboard**: Visualize plant health and growth metrics

## Tech Stack

- **Backend**: Flask (Python)
- **Deep Learning**: TensorFlow/Keras, YOLOv8
- **Frontend**: HTML, CSS, JavaScript
- **Database**: SQLAlchemy (ORM)
- **Authentication**: Flask-Login

## Installation

1. Clone the repository:

   ```bash
   git clone <repository-url>
   cd Plant_Growth_Predict
   ```

2. Create a virtual environment:

   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r web_application/req.txt
   ```

4. Set up environment variables:
   Create a `.env` file in the root directory and add your Groq API key:
   ```
   GROQ_API_KEY="your_groq_api_key_here"
   ```

## Running the Application

1. Start the Flask application:

   ```bash
   python run.py
   ```

2. Open your browser and navigate to:
   ```
   http://localhost:5000
   ```

## Usage

1. **Sign Up/Login**: Create an account or log in
2. **Upload Plant Images**: Use the dashboard to upload leaf or full plant images
3. **Get Predictions**: View disease predictions and plant growth metrics
4. **View Recommendations**: Get treatment recommendations for detected diseases
5. **Monitor Growth**: Track plant health over time with the growth predictor

## Supported Plants

Apple, Capsicum (Bell Pepper), Cherry, Corn, Grape, Peach, Potato, Rice, Strawberry, Tomato.

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

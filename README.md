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

## Project Structure

```
Plant_Growth_Predict/
├── run.py                          # Main entry point
├── web_application/
│   ├── app.py                      # Flask app initialization
│   ├── auth.py                     # Authentication routes
│   ├── main.py                     # Main routes
│   ├── models.py                   # Database models
│   ├── models/                     # Pre-trained ML models
│   │   ├── *_disease_classifier.keras    # Disease classifiers
│   │   ├── plant_identifier.pt     # Plant ID model
│   │   ├── yolo_plant_detector.pt  # YOLO detector
│   │   └── *_class_indices.json    # Class mappings
│   ├── growth_guides/              # Plant care guides (JSON)
│   ├── recommendations/            # Disease recommendations (JSON)
│   ├── static/                     # CSS, JS, images
│   ├── templates/                  # HTML templates
│   └── instance/                   # Instance configuration
└── README.md
```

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

- Apple
- Capsicum (Bell Pepper)
- Cherry
- Corn
- Grape
- Peach
- Potato
- Rice
- Strawberry
- Tomato

## Models

The application uses pre-trained deep learning models:

- **Disease Classification**: Keras models trained for multi-class disease detection per plant type
- **Plant Detection**: YOLOv8 for object detection
- **Plant Identification**: PyTorch model for plant species identification

## API Endpoints

- `POST /predict_leaf` - Classify leaf disease
- `POST /predict_full_plant` - Full plant analysis
- `GET /guides` - Plant care guides
- `GET /dashboard` - User dashboard
- `POST /login` - User authentication
- `POST /signup` - User registration

## Contributing

Contributions are welcome! Please follow these steps:

1. Fork the repository
2. Create a feature branch (`git checkout -b feature/AmazingFeature`)
3. Commit your changes (`git commit -m 'Add AmazingFeature'`)
4. Push to the branch (`git push origin feature/AmazingFeature`)
5. Open a Pull Request

## License

This project is licensed under the MIT License - see the LICENSE file for details.

## Contact

For questions or support, please contact [your-email@example.com](mailto:your-email@example.com)

---

**Last Updated**: February 2026

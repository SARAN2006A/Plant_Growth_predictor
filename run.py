# This imports the create_app function from your web_application package
from web_application.app import create_app

# Create the Flask app instance
app = create_app()

# This block runs the app's development server when you execute 'python run.py'
if __name__ == '__main__':
    app.run(debug=True)
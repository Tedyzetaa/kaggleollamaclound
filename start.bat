call py -m venv venv
call venv\Scripts\activate
call pip install customtkinter kaggle python-dotenv
call python kaggle_ollama_launcher.py
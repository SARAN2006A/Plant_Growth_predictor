# Location: web_application/models.py

from flask_login import UserMixin
from .app import db
from datetime import datetime

class User(UserMixin, db.Model):
    id = db.Column(db.Integer, primary_key=True)
    email = db.Column(db.String(150), unique=True, nullable=False)
    password = db.Column(db.String(150), nullable=False)
    name = db.Column(db.String(150))
    analyses = db.relationship('Analysis')
    # The user is now linked to conversations, not directly to messages
    conversations = db.relationship('Conversation')

class Analysis(db.Model):
    # ... (this class remains the same)
    id = db.Column(db.Integer, primary_key=True)
    image_filename = db.Column(db.String(150))
    condition = db.Column(db.String(150))
    confidence = db.Column(db.Float)
    date_created = db.Column(db.DateTime(timezone=True), default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))

# === NEW CONVERSATION TABLE ===
class Conversation(db.Model):
    """Defines the Conversation database table."""
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(150), default="New Chat")
    date_created = db.Column(db.DateTime(timezone=True), default=datetime.utcnow)
    user_id = db.Column(db.Integer, db.ForeignKey('user.id'))
    messages = db.relationship('ChatMessage')

class ChatMessage(db.Model):
    """Defines the ChatMessage table. Each message belongs to a conversation."""
    id = db.Column(db.Integer, primary_key=True)
    message = db.Column(db.Text, nullable=False)
    sender = db.Column(db.String(10), nullable=False) # 'user' or 'ai'
    date_created = db.Column(db.DateTime(timezone=True), default=datetime.utcnow)
    conversation_id = db.Column(db.Integer, db.ForeignKey('conversation.id'))
from django.urls import path

from . import views

urlpatterns = [
    path("", views.chat_view, name="chat"),
    path("voice/", views.audio_view, name="voice"),
    path("image/", views.image_view, name="image"),
]

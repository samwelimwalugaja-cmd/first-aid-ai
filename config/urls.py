from django.contrib import admin
from django.urls import include, path

from assistant import views

urlpatterns = [
    path("admin/", admin.site.urls),
    path("api/chat/", include("assistant.urls")),
    path("", views.index, name="index"),
]

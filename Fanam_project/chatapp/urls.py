from django.urls import path
from .views import Fanam_project

urlpatterns = [
    path("ask/", Fanam_project, name="Fanam_project"),
   
]

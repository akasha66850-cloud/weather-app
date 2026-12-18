from django.urls import path
from . import views

urlpatterns = [
    path('favourites/', views.favourites_page, name='favourites_page'),
    path('api/favourites/', views.favourites_list_create, name='api_favourites'),
    path('api/favourites/<int:fav_id>/', views.favourites_delete, name='api_favourites_delete'),
    path('api/favourites/reorder/', views.favourites_reorder, name='api_favourites_reorder'),
    path('api/favourites/import/', views.favourites_import, name='api_favourites_import'),
    # Deprecated alias for one release:
    path('api/favorites/', views.favourites_list_create, name='api_favorites_deprecated'),
    path('api/favorites/<int:fav_id>/', views.favourites_delete, name='api_favorites_delete_deprecated'),
]
